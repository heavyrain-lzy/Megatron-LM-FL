# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Experimental vocabulary-tiled linear cross entropy for sharded GPT heads."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from megatron.core.models.gpt.chunked_loss import _accumulate, _wgrad_result


@triton.jit
def _project_tile(
    X,
    W,
    Y,
    MAX,
    SUM,
    TARGET,
    LSE,
    DY,
    DZ,
    M,
    V,
    H: tl.constexpr,
    START,
    BWD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Group neighboring vocabulary tiles to reuse the same input rows.
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    z = tl.full((BM, BN), 0, tl.float32)
    for k in range(tl.cdiv(H, BK)):
        h = k * BK + tl.arange(0, BK)
        x = tl.load(X + i[:, None] * H + h[None, :], (i[:, None] < M) & (h[None, :] < H), 0.0)
        w = tl.load(W + j[:, None] * H + h[None, :], (j[:, None] < V) & (h[None, :] < H), 0.0)
        z = tl.dot(x, tl.trans(w), z)
    # Match the rounded low-precision output of the standalone LM head.
    z = z.to(X.dtype.element_ty).to(tl.float32)
    y = tl.load(Y + i, i < M, -100)
    match = (y[:, None] == (START + j[None, :])) & (j[None, :] < V)
    if BWD:
        norm = tl.load(LSE + i, i < M, 0.0)
        scale = tl.load(DY + i, i < M, 0.0)
        dz = (tl.exp(z - norm[:, None]) - match.to(tl.float32)) * scale[:, None]
        tl.store(
            DZ + i[:, None] * V + j[None, :],
            tl.where(y[:, None] == -100, 0.0, dz),
            (i[:, None] < M) & (j[None, :] < V),
        )
    else:
        z = tl.where(j[None, :] < V, z, -float("inf"))
        m = tl.max(z, 1)
        s = tl.sum(tl.exp(z - m[:, None]), 1)
        t = tl.sum(tl.where(match, z, 0.0), 1)
        off = i * tl.cdiv(V, BN) + tl.program_id(1)
        tl.store(MAX + off, m, i < M)
        tl.store(SUM + off, s, i < M)
        tl.store(TARGET + off, t, i < M)


def _stats(x, w, y, group):
    m, h = x.shape
    v = w.size(0)
    n = triton.cdiv(v, 128)
    stats = x.new_empty((3, m, n), dtype=torch.float32)
    _project_tile[(triton.cdiv(m, 64), n)](
        x, w, y, *stats, None, None, None, m, v, h, group.rank() * v, False, 64, 128, 64
    )
    maximum, sums, target = stats.unbind()
    peak = maximum.amax(1)
    if group.size() > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=group)
    sums.mul_(maximum.sub_(peak[:, None]).exp_())
    totals = torch.stack((sums.sum(1), target.sum(1)))
    if group.size() > 1:
        dist.all_reduce(totals, group=group)
    lse = totals[0].log() + peak
    return lse, (lse - totals[1]).masked_fill(y == -100, 0.0)


class _TiledLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, group, rows, fused):
        lse = x.new_empty(x.size(0), dtype=torch.float32)
        loss = torch.empty_like(lse)
        for start in range(0, x.size(0), rows):
            r = slice(start, start + rows)
            lse[r], loss[r] = _stats(x[r], w, y[r], group)
        ctx.save_for_backward(x, y, w, lse)
        ctx.rows, ctx.fused, ctx.offset = rows, fused, group.rank() * w.size(0)
        return loss

    @staticmethod
    def backward(ctx, dy):
        x, y, w, lse = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        dw = None
        if ctx.needs_input_grad[2]:
            dw = w.main_grad if ctx.fused else torch.zeros_like(w, dtype=torch.float32)
        # Recompute bounded dZ slabs. No full-vocabulary activation is saved.
        for start in range(0, x.size(0), ctx.rows):
            r = slice(start, start + ctx.rows)
            m, h = x[r].shape
            acc = x.new_zeros((m, h), dtype=torch.float32)
            for lo in range(0, w.size(0), 8192):
                cols = slice(lo, lo + 8192)
                v = w[cols].size(0)
                dz = x.new_empty((m, v))
                _project_tile[(triton.cdiv(m, 64), triton.cdiv(v, 128))](
                    x[r],
                    w[cols],
                    y[r],
                    None,
                    None,
                    None,
                    lse[r],
                    dy[r],
                    dz,
                    m,
                    v,
                    h,
                    ctx.offset + lo,
                    True,
                    64,
                    128,
                    64,
                )
                _accumulate(acc, dz, w[cols])
                if dw is not None:
                    _accumulate(dw[cols], dz.T, x[r])
                del dz
            dx[r].copy_(acc)
            del acc
        return dx, None, _wgrad_result(w, dw, ctx.fused), None, None, None


def tiled_linear_ce(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    rows: int,
    fused: bool,
) -> torch.Tensor:
    """Fuse local vocabulary projection and log-sum-exp, then merge TP statistics."""
    if not hidden.is_cuda or not weight.is_contiguous() or weight.numel() >= 2**31:
        raise ValueError("Tiled CE needs CUDA and a contiguous local weight with int32 offsets")
    seq, batch, h = hidden.shape
    rows = min(rows * batch, (2**31 - 1) // max(8192, h))
    loss = _TiledLinearCE.apply(
        hidden.contiguous().view(-1, h), labels.T.contiguous().view(-1), weight, group, rows, fused
    )
    return loss.view(seq, batch).T.contiguous()
