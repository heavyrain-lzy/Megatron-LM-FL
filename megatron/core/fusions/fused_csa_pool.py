# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed ratio-4 CSA overlap, softmax and value pooling."""

import torch
import triton
import triton.language as tl


@triton.jit
def _overlap_pool(
    K, S, FIRST, Y, DY, DK, DS, N, D: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr
):
    g = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    r = tl.arange(0, 8)
    # Match roll even for a non-initial CP halo at row zero.
    prev = tl.where(g == 0, N - 1, g - 1)
    row = tl.where(r < 4, prev * 8 + 2 * r, g * 8 + 2 * (r - 4) + 1)
    off = row[:, None] * D + c[None, :]
    valid = (r >= 4) | (tl.load(FIRST + g) == 0)
    s = tl.load(S + off, valid[:, None], other=-float("inf"))
    v = tl.load(K + off, valid[:, None], other=0.0).to(tl.float32)
    p = tl.exp(s - tl.max(s, axis=0)[None, :])
    p = p / tl.sum(p, axis=0)[None, :]
    y = tl.sum(p * v, axis=0)
    if BWD:
        dy = tl.load(DY + g * D + c).to(tl.float32)
        # Every input half has exactly one writer, including masked halves.
        tl.store(DK + off, p * dy[None, :])
        tl.store(DS + off, p * (v - y[None, :]) * dy[None, :])
    else:
        tl.store(Y + g * D + c, y)


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv, score, first, block, warps):
        n, _, width = kv.shape
        d = width // 2
        out = kv.new_empty((n, d))
        ctx.save_for_backward(kv, score, first)
        ctx.block = block
        ctx.warps = warps
        _overlap_pool[(n, d // block)](
            kv, score, first, out, None, None, None, n, d, block, False, num_warps=ctx.warps
        )
        return out

    @staticmethod
    def backward(ctx, dy):
        kv, score, first = ctx.saved_tensors
        dk, ds = torch.empty_like(kv), torch.empty_like(score)
        n, d = dy.shape
        block = ctx.block
        _overlap_pool[(n, d // block)](
            kv, score, first, None, dy.contiguous(), dk, ds, n, d, block, True, num_warps=ctx.warps
        )
        return dk, ds, None, None, None


def fused_csa_pool(
    kv: torch.Tensor, score: torch.Tensor, first: torch.Tensor, block: int = 128, warps: int = 1
) -> torch.Tensor:
    """Pool contiguous [groups, 4, 2 * head_dim] tensors with a document-start mask."""
    n, ratio, width = kv.shape
    if (
        not kv.is_cuda
        or n <= 0
        or ratio != 4
        or block not in (32, 64, 128)
        or width not in (256, 1024)
        or kv.numel() >= 2**31
        or score.shape != kv.shape
        or first.shape != (n,)
        or score.dtype != torch.float32
        or first.dtype != torch.bool
        or not all(t.is_contiguous() and t.device == kv.device for t in (kv, score, first))
    ):
        raise ValueError("Invalid packed CSA overlap pooling inputs")
    return _Pool.apply(kv, score, first, block, warps)
