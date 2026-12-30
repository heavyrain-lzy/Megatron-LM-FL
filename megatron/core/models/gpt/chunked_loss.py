# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bound the lifetime of both LM-head logits and cross-entropy activations."""

import torch
import torch.distributed as dist


class _ChunkedHeadLoss(torch.autograd.Function):
    """Recompute one projection and its per-token loss at a time."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, hidden, labels, weight, chunk_size, project_loss, fused_wgrad):
        ctx.save_for_backward(hidden, labels, weight)
        ctx.chunk_size = chunk_size
        ctx.project_loss = project_loss
        ctx.fused_wgrad = fused_wgrad
        # Autograd.Function.forward runs without recording the inner graph. Only
        # [B, chunk] losses survive each iteration, never logits or softmax.
        losses = [
            project_loss(x, y, weight)
            for x, y in zip(hidden.split(chunk_size), labels.split(chunk_size, dim=1))
        ]
        return torch.cat(losses, dim=1)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_loss):
        hidden, labels, weight = ctx.saved_tensors
        dx = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        dw = None
        for start in range(0, hidden.size(0), ctx.chunk_size):
            rows = slice(start, start + ctx.chunk_size)
            x = hidden[rows].detach().requires_grad_(True)
            with torch.enable_grad():
                loss = ctx.project_loss(x, labels[:, rows], weight)
            inputs = (x, weight) if weight.requires_grad else (x,)
            grads = torch.autograd.grad(loss, inputs, grad_loss[:, rows], allow_unused=True)
            if dx is not None:
                dx[rows].copy_(grads[0])
            if weight.requires_grad:
                # ColumnParallelLinear already accumulates into main_grad when
                # fused. Return its dummy gradient only once for the DDP hook.
                if ctx.fused_wgrad or dw is None:
                    dw = grads[1]
                else:
                    dw.add_(grads[1])
            del grads, loss
        return dx, None, dw, None, None, None


def _wgrad_result(weight, grad, fused):
    """Match ColumnParallelLinear's deferred DDP notification for fused wgrad."""
    if grad is None or not fused:
        return grad
    if grad.data_ptr() != weight.main_grad.data_ptr():
        weight.main_grad.add_(grad)
    if not hasattr(weight, "grad_added_to_main_grad"):
        return None
    weight.grad_added_to_main_grad = True
    from megatron.core.tensor_parallel import layers

    if layers.HAVE_TE:
        return layers.get_dummy_wgrad(
            list(weight.shape), weight.dtype, zero=getattr(weight, "zero_out_wgrad", False)
        )
    return torch.zeros_like(weight)


def _accumulate(out, a, b):
    """Accumulate BF16 GEMM into FP32 without an extra full weight tensor."""
    if out.dtype == a.dtype:
        out.addmm_(a, b)
    else:
        torch.addmm(out, a, b, out_dtype=out.dtype, out=out)


def _local_derivatives(x, y, w, size, ce, upstream=None):
    # No parameter hooks or communication on dX here. The outer autograd edge
    # sums TP contributions (or reduce-scatters them for sequence parallelism).
    dx = torch.empty_like(x)
    dw = torch.zeros_like(w, dtype=torch.float32) if w.requires_grad else None
    losses = []
    for start in range(0, x.shape[0], size):
        rows = slice(start, start + size)
        logits = torch.nn.functional.linear(x[rows], w).requires_grad_(True)
        with torch.enable_grad():
            loss = ce(y[:, rows], logits)
        grad = torch.ones_like(loss) if upstream is None else upstream[:, rows]
        dz = torch.autograd.grad(loss, logits, grad)[0].flatten(0, 1)
        dx[rows] = (dz @ w).view_as(x[rows])
        if dw is not None:
            _accumulate(dw, dz.T, x[rows].flatten(0, 1))
        losses.append(loss.detach())
        del logits, loss, dz
    return torch.cat(losses, 1), dx, dw


class _GradInForward(torch.autograd.Function):
    """Cache the local derivative of a sum without modifying main_grad in forward."""

    @staticmethod
    def forward(ctx, x, labels, weight, size, ce, fused, group):
        loss, dx, dw = _local_derivatives(x, labels, weight, size, ce)
        ctx.save_for_backward(x, labels, weight, dx, dw)
        ctx.size, ctx.ce, ctx.fused = size, ce, fused
        ctx.group = group
        return loss

    @staticmethod
    def backward(ctx, grad):
        x, labels, weight, dx, dw = ctx.saved_tensors
        scale = grad.flatten()[0]
        # A single dW only represents uniform scaling. Re-evaluate arbitrary
        # token weights instead of silently treating them as a batch scalar.
        replay = (grad != scale).any().int()
        if ctx.group.size() > 1:
            # Replay invokes TP collectives, so all shards must take the same path.
            dist.all_reduce(replay, op=dist.ReduceOp.MAX, group=ctx.group)
        if replay.item():
            _, dx, dw = _local_derivatives(x, labels, weight, ctx.size, ctx.ce, grad)
        else:
            dx = dx * scale
            if dw is not None and ctx.fused:
                weight.main_grad.addcmul_(dw, scale)
                dw = weight.main_grad
            elif dw is not None:
                dw = dw * scale
        return dx, None, _wgrad_result(weight, dw, ctx.fused), None, None, None, None


def _adaptive_rows(cfg, weight, batch):
    # Same local shard shape on every TP rank. Never use rank-specific free
    # memory here: a different number of chunks can deadlock CE collectives.
    te = cfg.cross_entropy_loss_fusion and cfg.cross_entropy_fusion_impl == "te"
    bytes_per_row = batch * weight.size(0) * (weight.element_size() + (0 if te else 8))
    limit = max(1, (cfg.cross_entropy_workspace_mb << 20) // bytes_per_row)
    return min(cfg.cross_entropy_chunk_size, max(1, limit // 128 * 128) if limit >= 128 else limit)


def compute_sft_head_loss(model, hidden, labels, mask, output_weight, gather_output):
    """Apply optional TP-local SFT loss strategies after the final decoder stage."""
    from megatron.core import tensor_parallel as tp
    from megatron.core.tensor_parallel import mappings
    from megatron.core.tensor_parallel.layers import (
        linear_with_grad_accumulation_and_async_allreduce,
    )

    cfg, layer, group = model.config, model.output_layer, model.pg_collection.tp
    mode = cfg.sft_loss_strategy
    if not isinstance(layer, tp.ColumnParallelLinear) or layer.bias is not None:
        raise ValueError("SFT loss strategies require a bias-free ColumnParallelLinear head")
    if cfg.defer_embedding_wgrad_compute or cfg.cuda_graph_impl == "full_iteration":
        raise ValueError("SFT loss strategies require immediate wgrad and an uncaptured loss")
    if group.size() > 1 and (layer.gather_output if gather_output is None else gather_output):
        raise ValueError("SFT parallel CE requires sharded vocabulary logits")
    weight = layer.weight if output_weight is None else output_weight
    if hasattr(weight, "__fsdp_param__"):
        raise ValueError("SFT loss strategies do not support FSDP-managed weights")
    fused = layer.gradient_accumulation_fusion

    # Gather SP once before selecting rows. CP groups retain independent local
    # sequences. Never toggle layer.sequence_parallel across PP microbatches.
    if layer.sequence_parallel:
        hidden = mappings.gather_from_sequence_parallel_region(hidden, group=group)
    if labels.shape != (hidden.size(1), hidden.size(0)):
        raise ValueError("Expected labels [batch, local sequence] matching the LM head")
    original_shape = labels.shape
    ids = None
    if cfg.mask_aware_cross_entropy and mask is not None:
        if mask.shape != labels.shape:
            raise ValueError("loss_mask must match labels")
        keep = mask.T.reshape(-1) != 0
        if group.size() > 1:
            # Detect mismatched compaction before launching variable-sized TP ops.
            votes = keep.int()
            dist.all_reduce(votes, group=group)
            if ((votes != 0) & (votes != group.size())).any().item():
                raise ValueError("loss_mask support must be identical within each TP group")
        ids = keep.nonzero().flatten()
        if ids.numel() == labels.numel():
            ids = None
        else:
            # Keep one dummy projection on empty CP shards so PP/DDP hooks
            # still see a zero gradient for the head and decoder.
            hidden = hidden.flatten(0, 1)
            if ids.numel():
                hidden = hidden.index_select(0, ids).unsqueeze(1)
                labels = labels.T.reshape(-1).index_select(0, ids).unsqueeze(0)
            else:
                hidden = hidden[:1].unsqueeze(1)
                labels = labels.new_zeros((1, 1))

    def project(x, w):
        if not layer.sequence_parallel:
            return layer(x, weight=w, runtime_gather_output=gather_output)[0]
        if not w.requires_grad:
            return torch.nn.functional.linear(x, w)
        return linear_with_grad_accumulation_and_async_allreduce(
            x, w, None, fused, False, False, tp_group=group, te_fl_prefer=cfg.te_fl_prefer
        )

    def project_loss(x, y, w):
        return model.compute_language_model_loss(y, model._scale_logits(project(x, w)))

    size = cfg.cross_entropy_chunk_size
    if mode == "adaptive":
        size = _adaptive_rows(cfg, weight, hidden.size(1))
    if mode == "legacy":
        logits = model._scale_logits(project(hidden, weight))
        loss = tp.vocab_parallel_cross_entropy_chunked(
            logits, labels.T.contiguous(), chunk_size=size, tp_group=group
        ).T.contiguous()
    elif mode == "tiled" or (mode == "grad_in_forward" and torch.is_grad_enabled()):
        if (
            cfg.use_mup
            or hidden.dtype not in (torch.bfloat16, torch.float16)
            or weight.dtype != hidden.dtype
        ):
            raise ValueError("Specialized SFT heads require matching BF16/FP16 tensors without MuP")
        if not layer.sequence_parallel:
            hidden = mappings.copy_to_tensor_model_parallel_region(hidden, group=group)
        if mode == "tiled":
            from megatron.core.fusions.fused_linear_ce import tiled_linear_ce

            loss = tiled_linear_ce(hidden, labels, weight, group, size, fused)
        else:
            loss = _GradInForward.apply(
                hidden, labels, weight, size, model.compute_language_model_loss, fused, group
            )
    elif (cfg.chunked_cross_entropy or mode in ("adaptive", "grad_in_forward")) and hidden.size(
        0
    ) > size:
        # In no-grad evaluation, grad_in_forward still needs bounded projections.
        loss = _ChunkedHeadLoss.apply(hidden, labels, weight, size, project_loss, fused)
    else:
        loss = project_loss(hidden, labels, weight)
    if ids is None:
        return loss
    restored = loss.new_zeros(original_shape.numel())
    restored.index_copy_(0, ids, loss.reshape(-1)[: ids.numel()])
    return restored.view(original_shape[1], original_shape[0]).T.contiguous()
