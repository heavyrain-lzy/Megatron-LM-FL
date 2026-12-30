# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pluggable execution-time cost models for sequence packing schedulers.

Each cost model estimates how long one packed bin takes to execute on a given
DPxCP rank.  The window scheduler groups similar-cost bins across DP replicas and within
an update; it does not predict individual pipeline stage times.

CP layout conventions
---------------------
Two CP layouts are supported:

``'zigzag'`` (default for standard attention)
    Token chunks are interleaved across ranks so that every rank sees a
    representative cross-section of the sequence.  For causal attention the
    expected KV length seen by any rank is ``L/2``, making the per-rank cost
    *symmetric* across ranks.  ``bin_cost ∝ Σ L² / cp``.

``'contiguous'``
    Rank ``i`` holds query tokens ``[i·L/cp, (i+1)·L/cp)``.  After the
    all-gather it sees all KV tokens.  For causal attention, rank ``i``
    attends to KV tokens ``[0, (i+0.5)·L/cp]`` on average, so the per-rank
    cost grows with rank index.  The *causal factor* for rank ``i`` is
    ``(i + 0.5) / cp``, meaning the last rank (``cp-1``) does up to
    ``(2·cp - 1)`` times more attention work than rank 0.
    DSv4-flash forces this layout (``attention_cp_layout='contiguous'``).

Implementations
---------------
FullAttentionCostModel
    Vanilla full causal attention.  Accepts ``cp_layout`` to select the
    correct per-rank factor.  Defaults to ``'zigzag'`` for backward
    compatibility with the existing DCP workload formula.

DSv4HybridCostModel
    DeepSeek-V4 / DSv4-flash hybrid attention with MLA full-attention
    layers, NSA layers, and MoE FFN. The full-attention term uses the
    configured layout; the sparse attention and FFN terms are symmetric
    approximations.

Usage
-----
Pass a cost model instance to ``WindowBalancedScheduler``::

    from megatron.core.datasets.cost_models import DSv4HybridCostModel
    cost = DSv4HybridCostModel.from_config(transformer_config)
    scheduler = WindowBalancedScheduler(..., cost_model=cost)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Protocol, runtime_checkable

# Recognised CP layout identifiers
CPLayout = Literal['zigzag', 'contiguous']


def _causal_factor(cp_rank: int, cp_size: int, layout: CPLayout) -> float:
    """Return the per-rank causal-attention FLOPs factor.

    For *zigzag* layout every rank has a symmetric view of the sequence, so
    the factor is ``0.5`` (average KV fraction seen = half the sequence).
    For *contiguous* layout rank ``i`` sees KV tokens ``[0, (i+0.5)·L/cp]``
    on average, giving factor ``(i + 0.5) / cp``.
    """
    if layout == 'contiguous':
        cp_size = max(cp_size, 1)
        return (max(0, min(cp_rank, cp_size - 1)) + 0.5) / cp_size
    # zigzag (and anything unrecognised): symmetric
    return 0.5


@runtime_checkable
class CostModel(Protocol):
    """Protocol satisfied by every cost-model implementation."""

    def bin_cost(self, seqlens: List[int], cp_rank: int, cp_size: int) -> float:
        """Return an execution-time proxy for one packed bin on ``cp_rank``.

        Parameters
        ----------
        seqlens:
            Real (unpadded) token lengths of every sub-sequence in the bin.
        cp_rank:
            The DPxCP rank that will execute this bin.  For zigzag layouts the
            value is ignored (symmetric cost); for contiguous layouts it
            adjusts the causal-mask factor.
        cp_size:
            Runtime CP group size for this bin.

        Returns
        -------
        float
            Larger → slower.  Units are arbitrary but must be consistent
            across all calls within one scheduling pass.
        """
        ...


# ---------------------------------------------------------------------------
# Full causal attention — zigzag or contiguous CP layout
# ---------------------------------------------------------------------------


@dataclass
class FullAttentionCostModel:
    """Full causal attention cost model, layout-aware.

    Parameters
    ----------
    cp_layout:
        ``'zigzag'`` (default) — symmetric per-rank cost,
        ``bin_cost = Σ L² / cp``, matching the existing DCP workload formula.

        ``'contiguous'`` — rank-dependent cost,
        ``bin_cost = Σ L² / cp * 2 * (cp_rank + 0.5) / cp``.
        Use this whenever ``attention_cp_layout='contiguous'`` is set in the
        transformer config (e.g. for any model that forces contiguous CP).

    linear_token_weight:
        Projection and MLP work per token in attention-normalized units. Zero
        retains the attention-only proxy.
    """

    cp_layout: CPLayout = 'zigzag'
    linear_token_weight: float = 0.0

    def bin_cost(self, seqlens: List[int], cp_rank: int, cp_size: int) -> float:
        """Score one CP lane using causal attention and optional per-token work."""
        cp_size = max(cp_size, 1)
        total_l2 = sum(length * length for length in seqlens)
        factor = _causal_factor(cp_rank, cp_size, self.cp_layout)
        return (2 * factor * total_l2 + self.linear_token_weight * sum(seqlens)) / cp_size


# ---------------------------------------------------------------------------
# DSv4-flash: MLA full-attn + NSA + MoE FFN, contiguous CP layout
# ---------------------------------------------------------------------------


@dataclass
class DSv4HybridCostModel:
    """Cost model for DeepSeek-V4 / DSv4-flash hybrid attention.

    Parameters
    ----------
    n_full_attn_layers:
        Number of MLA full-attention layers.  Each contributes
        ``sum(L_i^2) / cp * causal_factor(cp_rank)`` FLOPs.
    n_nsa_layers:
        Number of NSA (native sparse attention) layers.  Each NSA layer
        attends to a sliding window of ``nsa_window_size`` tokens per query,
        plus a small number of globally compressed KV tokens.  FLOPs ≈ linear
        in total token count per layer.
    nsa_window_size:
        Sliding-window context for NSA layers (tokens).
    nsa_global_tokens:
        Approximate number of globally compressed KV tokens per NSA layer.
        These are attended by every query regardless of position.
    n_layers:
        Total number of transformer layers (attention + FFN combined, used to
        derive the FFN contribution when ``n_moe_layers`` is not set).
    n_moe_layers:
        Number of MoE FFN layers.  Defaults to ``n_layers`` if not set.
    moe_topk:
        Number of experts activated per token.
    n_experts:
        Total number of MoE experts.
    hidden_size:
        Model hidden dimension (used to convert FLOPs to a comparable unit).
    w_full_attn:
        Weight multiplier for the full-attention term (tune via profiling).
    w_nsa:
        Weight multiplier for the NSA term.
    w_ffn:
        Weight multiplier for the MoE FFN term.

    Notes
    -----
    **Contiguous CP causal factor**: in contiguous CP, rank ``i`` holds
    query tokens ``[i·L/cp, (i+1)·L/cp)`` and after the all-gather sees all
    KV tokens.  For causal attention, rank ``i`` attends to KV tokens
    ``[0, (i+0.5)·L/cp]`` on average, giving a per-rank attention FLOPs
    factor of ``(i + 0.5) / cp`` relative to the full-sequence cost.
    """

    n_full_attn_layers: int
    n_nsa_layers: int
    nsa_window_size: int
    nsa_global_tokens: int
    n_layers: int
    moe_topk: int
    n_experts: int
    hidden_size: int
    n_moe_layers: Optional[int] = None
    cp_layout: CPLayout = 'contiguous'  # DSv4 always uses contiguous CP
    w_full_attn: float = 1.0
    w_nsa: float = 1.0
    w_ffn: float = 1.0

    def __post_init__(self):
        if self.n_moe_layers is None:
            self.n_moe_layers = self.n_layers

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config) -> "DSv4HybridCostModel":
        """Build from a ``TransformerConfig`` (or any object with the same attrs).

        Fields read (all must be present for DSv4):
          ``num_layers``, ``hidden_size``, ``moe_router_topk``,
          ``num_moe_experts``, ``csa_compress_ratios``,
          ``attention_cp_layout`` (defaults to ``'contiguous'`` if absent).

        The NSA sliding-window size is derived from ``csa_compress_ratios``:
        ratio=0 → full-attention layer, ratio=4 or ratio=128 → NSA layer.
        A ratio=4 layer uses a window of roughly ``hidden_size // 8`` tokens
        (heuristic; override ``nsa_window_size`` after construction if needed).
        """
        num_layers = config.num_layers
        hidden_size = config.hidden_size
        topk = getattr(config, 'moe_router_topk', 2)
        n_experts = getattr(config, 'num_moe_experts', 1) or 1
        compress = list(getattr(config, 'csa_compress_ratios', None) or [])
        cp_layout: CPLayout = getattr(config, 'attention_cp_layout', 'contiguous')
        if cp_layout not in ('zigzag', 'contiguous'):
            cp_layout = 'contiguous'

        # Count layer types from csa_compress_ratios
        # ratio 0  → global full-attention (MLA)
        # ratio 4  → NSA compressed (smaller window)
        # ratio 128→ NSA highly compressed
        n_full = sum(1 for r in compress if r == 0)
        n_nsa = sum(1 for r in compress if r in (4, 128))
        # layers not covered by compress_ratios default to full-attention
        n_full += max(0, num_layers - len(compress))

        # NSA window heuristic: ratio-4 ≈ hidden/8, ratio-128 ≈ hidden/32
        nsa_windows = [
            hidden_size // 8 if r == 4 else hidden_size // 32 for r in compress if r in (4, 128)
        ]
        nsa_window = int(sum(nsa_windows) / len(nsa_windows)) if nsa_windows else hidden_size // 8
        nsa_global = getattr(config, 'nsa_global_tokens', 64)

        return cls(
            n_full_attn_layers=n_full,
            n_nsa_layers=n_nsa,
            nsa_window_size=nsa_window,
            nsa_global_tokens=nsa_global,
            n_layers=num_layers,
            moe_topk=topk,
            n_experts=n_experts,
            hidden_size=hidden_size,
            cp_layout=cp_layout,
        )

    # ------------------------------------------------------------------
    # Core cost function
    # ------------------------------------------------------------------

    def bin_cost(self, seqlens: List[int], cp_rank: int, cp_size: int) -> float:
        """Estimate execution time proxy for one bin on ``cp_rank``.

        Three terms are summed:

        1. Full-attention (MLA, causal):
           Layout-aware causal factor via ``_causal_factor``.
           ``w_full * n_full * sum(L^2) / cp * 2 * causal_factor``
           For contiguous CP: ``causal_factor = (cp_rank + 0.5) / cp``
           For zigzag CP:     ``causal_factor = 0.5`` (symmetric)

        2. NSA layers (sliding-window + global compressed KV):
           Rank symmetry is approximate regardless of layout (window size >>
           position skew for most tokens), so a uniform ``/ cp`` is used.
           ``w_nsa * n_nsa * sum(L) * (window/2 + global) / cp``

        3. MoE FFN (token-local, empirical linear proxy):
           ``w_ffn * n_moe * sum(L) * topk / n_experts``
        """
        total_L = sum(seqlens)
        total_L2 = sum(L * L for L in seqlens)

        cp_size = max(cp_size, 1)
        causal_factor = _causal_factor(cp_rank, cp_size, self.cp_layout)

        # 1. Full-attention term
        full_attn = (
            self.w_full_attn
            * self.n_full_attn_layers
            * total_L2
            / cp_size
            * causal_factor
            * 2  # normalise so zigzag (factor=0.5) gives same scale as Σ L²/cp
        )

        # 2. NSA term (layout-independent approximation)
        nsa_effective_kv = self.nsa_window_size / 2.0 + self.nsa_global_tokens
        nsa_attn = self.w_nsa * self.n_nsa_layers * total_L * nsa_effective_kv / cp_size

        # 3. MoE FFN term (linear heuristic, not per-rank FLOP accounting)
        ffn = (
            self.w_ffn
            * (self.n_moe_layers or self.n_layers)
            * total_L
            * self.moe_topk
            / self.n_experts
        )

        return full_attn + nsa_attn + ffn


# ---------------------------------------------------------------------------
# DSv4 contiguous CP layout
# ---------------------------------------------------------------------------


@dataclass
class DSv4ContiguousCostModel:
    """Work proxy for native window / CSA / HCA layers on a packed CP lane."""

    ratios: tuple[int, ...]
    window: int
    index_topk: int | None
    token_weight: float

    @classmethod
    def from_config(cls, config):
        """Read the native compression pattern and active FFN width."""
        if getattr(config, 'attention_cp_layout', 'contiguous') != 'contiguous':
            raise ValueError('dsv4_contiguous requires contiguous attention CP layout')
        topk = None if getattr(config, 'csa_dense_mode', False) else config.dsa_indexer_topk
        # Heuristic linear term for projections and active FFN, expressed in
        # attention-key units. It does not account for expert dispatch skew.
        width = getattr(config, 'moe_ffn_hidden_size', None) or config.ffn_hidden_size
        active = (getattr(config, 'moe_router_topk', None) or 1) if config.num_moe_experts else 1
        token_weight = config.hidden_size + active * width
        return cls(tuple(config.csa_compress_ratios), config.csa_window_size, topk, token_weight)

    @staticmethod
    def _prefix_sum(n, ratio, limit=None):
        """Sum min(floor(q / ratio), limit) for q in [0, n)."""
        if limit is not None:
            capped = min(n, limit * ratio)
        else:
            capped = n
        blocks, tail = divmod(capped, ratio)
        return ratio * blocks * (blocks - 1) // 2 + blocks * tail + (n - capped) * (limit or 0)

    def bin_cost(self, seqlens, cp_rank, cp_size):
        """Estimate work over the packed query interval assigned to this CP lane."""
        # Native CSA slices the flattened packed stream, not every document
        # individually. Intersect this lane with each document's query rows.
        size = sum(seqlens)
        start = (size * cp_rank) // cp_size
        end = (size * (cp_rank + 1)) // cp_size
        cost = (end - start) * self.token_weight * len(self.ratios)
        offset = 0
        n4 = self.ratios.count(4)
        n128 = self.ratios.count(128)
        for length in seqlens:
            lo, hi = max(0, start - offset), min(length, end - offset)
            offset += length
            if lo >= hi:
                continue
            window_keys = self._prefix_sum(hi + 1, 1, self.window) - self._prefix_sum(
                lo + 1, 1, self.window
            )
            cost += len(self.ratios) * window_keys
            if n4:
                for cap in (self.index_topk, None) if self.index_topk is not None else (None,):
                    cost += n4 * (
                        self._prefix_sum(hi + 1, 4, cap) - self._prefix_sum(lo + 1, 4, cap)
                    )
            if n128:
                cost += n128 * (self._prefix_sum(hi + 1, 128) - self._prefix_sum(lo + 1, 128))
        return cost


def _auto_cost_model(config) -> CostModel:
    """Select a cost model based on ``config`` fields."""
    variant = getattr(config, 'experimental_attention_variant', None)
    if variant == 'dsv4_hybrid':
        return DSv4HybridCostModel.from_config(config)
    # Standard full attention — read layout from config
    layout: CPLayout = getattr(config, 'attention_cp_layout', 'zigzag')
    if layout not in ('zigzag', 'contiguous'):
        layout = 'zigzag'
    return FullAttentionCostModel(cp_layout=layout)


def _full_attention_from_config(config) -> CostModel:
    layout: CPLayout = getattr(config, 'attention_cp_layout', 'zigzag')
    if layout not in ('zigzag', 'contiguous'):
        layout = 'zigzag'
    return FullAttentionCostModel(cp_layout=layout)


def _dense_transformer_from_config(config) -> CostModel:
    """Add the dense projection and MLP work in attention-normalized units."""
    model = _full_attention_from_config(config)
    hidden = config.hidden_size
    q_width = config.num_attention_heads * (
        getattr(config, 'kv_channels', None) or hidden // config.num_attention_heads
    )
    kv_groups = getattr(config, 'num_query_groups', None) or config.num_attention_heads
    kv_width = q_width * kv_groups / config.num_attention_heads
    ffn_width = config.ffn_hidden_size
    ffn_projections = 3 if getattr(config, 'gated_linear_unit', False) else 2
    # Causal QK and PV each have a half-triangular token domain. In
    # units of 2*Q_width FLOPs, projection/MLP costs are linear in tokens.
    output_gate = hidden * q_width if getattr(config, 'attention_output_gate', False) else 0
    model.linear_token_weight = (
        2 * hidden * (q_width + kv_width) + ffn_projections * hidden * ffn_width + output_gate
    ) / q_width
    return model


_COST_MODEL_REGISTRY = {
    'full_attention': _full_attention_from_config,
    'dense_transformer': _dense_transformer_from_config,
    'dsv4_hybrid': lambda cfg: DSv4HybridCostModel.from_config(cfg),
    'dsv4_contiguous': DSv4ContiguousCostModel.from_config,
    'auto': _auto_cost_model,
}


def build_cost_model(config) -> CostModel:
    """Return the appropriate cost model for *config*.

    Reads ``config.packing_cost_model`` (default ``'auto'``).  Recognised
    values: ``'full_attention'``, ``'dense_transformer'``, ``'dsv4_hybrid'``,
    ``'dsv4_contiguous'``, ``'auto'``.

    Both ``full_attention`` and ``auto`` also read
    ``config.attention_cp_layout`` (``'zigzag'`` or ``'contiguous'``)
    to select the correct per-rank causal factor.
    ``DSv4HybridCostModel.from_config`` reads ``attention_cp_layout``
    directly from the config object.
    """
    name = getattr(config, 'packing_cost_model', 'auto') or 'auto'
    factory = _COST_MODEL_REGISTRY.get(name)
    if factory is None:
        raise ValueError(
            f"Unknown packing_cost_model '{name}'. "
            f"Valid choices: {sorted(_COST_MODEL_REGISTRY)}"
        )
    return factory(config)
