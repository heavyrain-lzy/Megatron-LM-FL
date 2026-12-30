# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed overlap pooling checks against the eager compressor operations."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa import (
    Compressor,
    _pool_compressor_values,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize("group_ids", [[0], [4, 5, 0, 1, 0, -1, -1]])
def test_fused_csa_pool(dim, group_ids):
    """Exercise a CP halo, a document boundary and unused capacity."""
    pytest.importorskip("triton")
    from megatron.core.fusions.fused_csa_pool import fused_csa_pool

    torch.manual_seed(123)
    first = torch.tensor(group_ids, device="cuda") == 0
    kv = torch.randn(len(group_ids), 4, 2 * dim, device="cuda", dtype=torch.bfloat16)
    kv.requires_grad_()
    score = torch.randn_like(kv, dtype=torch.float32, requires_grad=True)
    ape = torch.randn_like(score[0], requires_grad=True)
    module = SimpleNamespace(head_dim=dim)
    overlap = Compressor._overlap_transform_thd
    ref = _pool_compressor_values(
        overlap(module, kv.unsqueeze(2), first, 0),
        overlap(module, (score + ape).unsqueeze(2), first, -float("inf")),
        kv.dtype,
    ).squeeze(1)
    got = fused_csa_pool(kv, score + ape, first)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0.008)
    grad = torch.randn_like(ref)
    inputs = (kv, score, ape)
    for a, b in zip(torch.autograd.grad(got, inputs, grad), torch.autograd.grad(ref, inputs, grad)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0.008 if a.dtype == kv.dtype else 1e-4)
