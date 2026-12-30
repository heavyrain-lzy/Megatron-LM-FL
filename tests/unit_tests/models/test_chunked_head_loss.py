# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Regression tests for chunking before the GPT vocabulary projection."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core import parallel_state, tensor_parallel
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.models.gpt.chunked_loss import _adaptive_rows, _ChunkedHeadLoss
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("size", [1, 4, 11, 16])
@pytest.mark.parametrize("train_weight", [False, True])
def test_chunked_head_loss(size, train_weight):
    """Check uneven tails, nonuniform supervision, frozen weights and recomputation."""
    torch.manual_seed(11)
    hidden = torch.randn(11, 2, 8, device="cuda", requires_grad=True)
    weight = torch.randn(19, 8, device="cuda", requires_grad=train_weight)
    labels = torch.randint(19, (2, 11), device="cuda")
    labels[0, 1::2] = -100
    upstream = torch.rand(2, 11, device="cuda")
    upstream[:, :4] = 0
    calls = []

    def project_loss(x, y, w):
        calls.append(x.shape[0])
        logits = F.linear(x, w).permute(1, 2, 0)
        return F.cross_entropy(logits, y, reduction="none")

    inputs = (hidden, weight) if train_weight else (hidden,)
    expected = project_loss(hidden, labels, weight)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    calls.clear()
    actual = _ChunkedHeadLoss.apply(hidden, labels, weight, size, project_loss, False)
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, inputs, upstream)
    assert calls == [len(chunk) for chunk in hidden.split(size)] * 2
    for grad, ref in zip(grads, expected_grads):
        torch.testing.assert_close(grad, ref)


def test_invalid_head_chunk_size():
    """Reject invalid chunk sizes before launching training."""
    with pytest.raises(ValueError, match="cross_entropy_chunk_size"):
        ModelParallelConfig(chunked_cross_entropy=True, cross_entropy_chunk_size=0)


def test_adaptive_rows():
    """The budget accounts for batch size, shard width, dtype and the configured cap."""
    cfg = ModelParallelConfig(
        sft_loss_strategy="adaptive",
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        cross_entropy_workspace_mb=256,
    )
    w = torch.empty((129280, 1), dtype=torch.bfloat16)
    assert _adaptive_rows(cfg, w, 1) == 1024
    assert _adaptive_rows(cfg, w, 2) == 512
    assert _adaptive_rows(cfg, w[:64640], 1) == 2048
    cfg.cross_entropy_workspace_mb = 1
    assert _adaptive_rows(cfg, w, 1) == 4
    assert _adaptive_rows(cfg, w, 5) == 1
    with pytest.raises(ValueError, match="workspace"):
        ModelParallelConfig(sft_loss_strategy="adaptive", cross_entropy_workspace_mb=0)


@pytest.fixture(scope="module")
def tp_group():
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    yield parallel_state.get_tensor_model_parallel_group()
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("mode", ["standard", "adaptive", "grad_in_forward", "tiled", "legacy"])
@pytest.mark.parametrize("case", ["empty", "uniform", "weighted"])
def test_sft_head_vs_pytorch(tp_group, mode, case):
    """Check [B,S] restoration and unfused parameter gradients with an uneven tail."""
    torch.manual_seed(123)
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False,
        perform_initialization=False,
        sft_loss_strategy=mode,
        mask_aware_cross_entropy=True,
        cross_entropy_chunk_size=7,
    )
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    model.config = cfg
    model.pg_collection = ProcessGroupCollection(tp=tp_group)
    model.share_embeddings_and_output_weights = False
    model.post_process = True
    model.output_layer = tensor_parallel.ColumnParallelLinear(
        64,
        261,
        config=cfg,
        init_method=cfg.init_method,
        bias=False,
        gather_output=False,
        tp_group=tp_group,
    )
    w = model.output_layer.weight
    torch.nn.init.normal_(w, std=0.01)
    x = torch.randn(13, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(261, (2, 13), device="cuda")
    if mode == "tiled":
        y[0, 1::2] = -100
    mask = torch.rand_like(y, dtype=torch.float32)
    mask[mask < 0.3] = 0
    if case == "empty":
        mask.zero_()
    elif case == "uniform":
        mask = (mask != 0).float() * 0.5
    expected = F.cross_entropy(F.linear(x, w).float().permute(1, 2, 0), y, reduction="none")
    dx_ref, dw_ref = torch.autograd.grad(expected, (x, w), mask)
    loss = model._postprocess(x, None, None, y, None, None, None, loss_mask=mask)
    torch.testing.assert_close(loss, expected.masked_fill(mask == 0, 0), rtol=1e-5, atol=1e-5)
    dx, dw = torch.autograd.grad(loss, (x, w), mask)
    for grad, ref in ((dx, dx_ref), (dw, dw_ref)):
        delta = (grad.float() - ref.float()).norm()
        assert delta <= 0.012 * ref.float().norm()
    if mode == "grad_in_forward":
        sizes = []
        hook = model.output_layer.register_forward_pre_hook(
            lambda module, inputs: sizes.append(inputs[0].size(0))
        )
        with torch.no_grad():
            result = model._postprocess(x, None, None, y, None, None, None, loss_mask=mask)
        hook.remove()
        torch.testing.assert_close(result, loss.detach())
        assert max(sizes) <= cfg.cross_entropy_chunk_size


def test_legacy_fp32_input_is_preserved(tp_group):
    """FP32 CE workspace must not alias the logits saved for recomputation."""
    x = torch.randn(13, 2, 33, device="cuda", requires_grad=True)
    labels = torch.randint(33, (13, 2), device="cuda")
    original = x.detach().clone()
    loss = tensor_parallel.vocab_parallel_cross_entropy_chunked(
        x, labels, chunk_size=5, tp_group=tp_group
    )
    reference = F.cross_entropy(x.flatten(0, 1), labels.flatten(), reduction="none")
    torch.testing.assert_close(loss.flatten(), reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss.sum(), x)[0], torch.autograd.grad(reference.sum(), x)[0]
    )
    torch.testing.assert_close(x.detach(), original)
