"""CPU regression tests for the static-CP window packing planner."""

import random
import unittest
from unittest.mock import MagicMock


class TestFullAttentionCostModel(unittest.TestCase):
    def setUp(self):
        from megatron.core.datasets.cost_models import FullAttentionCostModel

        self.model = FullAttentionCostModel()  # defaults to zigzag

    def test_single_seq(self):
        # zigzag: factor=0.5, ×2 normalisation → result = Σ L²/cp
        cost = self.model.bin_cost([8192], cp_rank=0, cp_size=4)
        expected = 8192**2 / 4
        self.assertAlmostEqual(cost, expected)

    def test_dense_transformer_includes_projection_and_ffn_work(self):
        from types import SimpleNamespace

        from megatron.core.datasets.cost_models import build_cost_model

        config = SimpleNamespace(
            packing_cost_model='dense_transformer',
            hidden_size=128,
            num_attention_heads=4,
            num_query_groups=2,
            ffn_hidden_size=256,
            gated_linear_unit=True,
            attention_output_gate=True,
        )
        model = build_cost_model(config)
        # Projection, MLP, and output-gate weights are 384, 768, and 128.
        self.assertEqual(model.bin_cost([10, 20], 0, 2), (500 + 1280 * 30) / 2)

    def test_multiple_seqs(self):
        seqlens = [4096, 2048, 1024]
        cost = self.model.bin_cost(seqlens, cp_rank=2, cp_size=4)
        expected = sum(L**2 for L in seqlens) / 4
        self.assertAlmostEqual(cost, expected)

    def test_rank_independent(self):
        """Zigzag layout is symmetric — cp_rank must not affect cost."""
        seqlens = [8192]
        c0 = self.model.bin_cost(seqlens, cp_rank=0, cp_size=4)
        c3 = self.model.bin_cost(seqlens, cp_rank=3, cp_size=4)
        self.assertAlmostEqual(c0, c3)

    def test_contiguous_layout_rank_monotone(self):
        """Contiguous layout: cost must increase strictly with cp_rank."""
        from megatron.core.datasets.cost_models import FullAttentionCostModel

        m = FullAttentionCostModel(cp_layout='contiguous')
        cp_size = 4
        costs = [m.bin_cost([8192], cp_rank=r, cp_size=cp_size) for r in range(cp_size)]
        for i in range(cp_size - 1):
            self.assertLess(costs[i], costs[i + 1])

    def test_contiguous_rank_ratio(self):
        """Contiguous cp=4: rank-3/rank-0 ratio = (3+0.5)/(0+0.5) = 7."""
        from megatron.core.datasets.cost_models import FullAttentionCostModel

        m = FullAttentionCostModel(cp_layout='contiguous')
        c0 = m.bin_cost([8192], cp_rank=0, cp_size=4)
        c3 = m.bin_cost([8192], cp_rank=3, cp_size=4)
        self.assertAlmostEqual(c3 / c0, 7.0, places=5)


class TestDSv4HybridCostModel(unittest.TestCase):
    def setUp(self):
        from megatron.core.datasets.cost_models import DSv4HybridCostModel

        # Minimal DSv4 config: 60 layers, 10 full-attn, 50 NSA, MoE topk=8/128
        self.model = DSv4HybridCostModel(
            n_full_attn_layers=10,
            n_nsa_layers=50,
            nsa_window_size=1024,
            nsa_global_tokens=64,
            n_layers=60,
            moe_topk=8,
            n_experts=128,
            hidden_size=7168,
        )

    def test_contiguous_rank_factor(self):
        """Higher cp_rank must have strictly higher cost (causal factor)."""
        seqlens = [32768]
        cp_size = 8
        costs = [self.model.bin_cost(seqlens, cp_rank=r, cp_size=cp_size) for r in range(cp_size)]
        for i in range(cp_size - 1):
            self.assertLess(
                costs[i],
                costs[i + 1],
                f"rank {i} cost {costs[i]:.2e} should be < rank {i+1} cost {costs[i+1]:.2e}",
            )

    def test_rank_ratio(self):
        """Rank 7 / rank 0 cost ratio should be (7.5/0.5)=15 for the full-attn term."""
        seqlens = [32768]
        cp_size = 8
        # Strip NSA and FFN terms by setting their counts to 0 for isolation
        from megatron.core.datasets.cost_models import DSv4HybridCostModel

        m = DSv4HybridCostModel(
            n_full_attn_layers=1,
            n_nsa_layers=0,
            nsa_window_size=0,
            nsa_global_tokens=0,
            n_layers=1,
            moe_topk=0,
            n_experts=1,
            hidden_size=1,
        )
        c0 = m.bin_cost(seqlens, cp_rank=0, cp_size=cp_size)
        c7 = m.bin_cost(seqlens, cp_rank=7, cp_size=cp_size)
        ratio = c7 / c0
        self.assertAlmostEqual(ratio, 15.0, places=5)

    def test_from_config(self):
        """from_config should not raise for a minimal mock config."""
        from megatron.core.datasets.cost_models import DSv4HybridCostModel

        cfg = MagicMock()
        cfg.num_layers = 61
        cfg.hidden_size = 7168
        cfg.moe_router_topk = 8
        cfg.num_moe_experts = 128
        cfg.csa_compress_ratios = [0] * 3 + [4] * 58  # 3 full + 58 NSA
        cfg.nsa_global_tokens = 64
        cfg.attention_cp_layout = 'contiguous'
        m = DSv4HybridCostModel.from_config(cfg)
        self.assertEqual(m.n_full_attn_layers, 3)
        self.assertEqual(m.n_nsa_layers, 58)
        self.assertEqual(m.cp_layout, 'contiguous')

    def test_from_config_default_layout(self):
        """Absent attention_cp_layout falls back to contiguous (DSv4)."""
        from megatron.core.datasets.cost_models import DSv4HybridCostModel

        cfg = MagicMock()
        cfg.num_layers = 4
        cfg.hidden_size = 256
        cfg.moe_router_topk = 2
        cfg.num_moe_experts = 8
        cfg.csa_compress_ratios = [0, 4, 4, 4]
        cfg.attention_cp_layout = None  # getattr default branch
        # Simulate a config where the attribute is missing entirely:
        del cfg.attention_cp_layout
        cfg.attention_cp_layout = 'weird'  # invalid value must be coerced
        m = DSv4HybridCostModel.from_config(cfg)
        self.assertEqual(m.cp_layout, 'contiguous')


# ---------------------------------------------------------------------------
# BFD packing tests
# ---------------------------------------------------------------------------


class TestWindowBalancedBFD(unittest.TestCase):
    def _make_scheduler(self, dp=2, cp=1, capacity=8192, window_steps=1):
        from megatron.core.datasets.cost_models import FullAttentionCostModel
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        return WindowBalancedScheduler(
            max_seqlen_per_dp_cp_rank=capacity,
            cp_size=cp,
            dp_size=dp,
            microbatch_group_size_per_vp_stage=None,
            window_steps=window_steps,
            cost_model=FullAttentionCostModel(),
        )

    def test_best_fit_breaks_ties_by_index_and_respects_document_limit(self):
        sched = self._make_scheduler(capacity=10)
        sched.max_num_seqs = 2
        bins = sched._bfd_pack(enumerate([6, 6, 3, 3, 1, 1]))
        self.assertEqual(bins, [[0, 2], [1, 3], [4, 5]])

    def test_repeated_splits_break_equal_cost_ties_by_index(self):
        sched = self._make_scheduler(dp=3)
        lengths = dict.fromkeys(range(8), 1)
        steps = sched._assign_window([list(lengths)], lengths)
        self.assertEqual(steps, [[[[4, 5, 6, 7], [0, 1], [2, 3]]]])

    def test_all_seqs_covered(self):
        sched = self._make_scheduler(dp=2, cp=1, capacity=8192)
        id_seqlens = [(i, random.randint(512, 4096)) for i in range(20)]
        bins = sched._bfd_pack(id_seqlens)
        all_gids = [gid for b in bins for gid in b]
        self.assertEqual(sorted(all_gids), list(range(20)))

    def test_bin_capacity_not_exceeded(self):
        sched = self._make_scheduler(dp=2, cp=1, capacity=8192)
        id_seqlens = [(i, random.randint(512, 4096)) for i in range(30)]
        seqlen_map = dict(id_seqlens)
        bins = sched._bfd_pack(id_seqlens)
        for b in bins:
            total = sum(seqlen_map[g] for g in b)
            self.assertLessEqual(total, 8192)

    def test_reject_oversized(self):
        sched = self._make_scheduler(dp=2, cp=1, capacity=4096)
        with self.assertRaises(ValueError):
            sched._bfd_pack([(0, 8192)])


class TestWindowAssignment(unittest.TestCase):
    def _scheduler(self, dp=2, cp=1, steps=2, vpp_group=None):
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        return WindowBalancedScheduler(100, cp, dp, vpp_group, window_steps=steps)

    def test_pipeline_pairs_long_and_short_documents_across_updates(self):
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        scheduler = WindowBalancedScheduler(
            320, 2, 2, None, window_steps=4, strategy="bfd_pipeline", pp_size=2
        )
        # Only two updates remain. Each has four documents of the same length.
        lengths = dict(enumerate([384] * 4 + [256] * 4))
        steps = scheduler.plan_window(lengths, n_steps=2)
        self.assertEqual([len(step) for step in steps], [1, 1])
        seen = []
        for (row,) in steps:
            self.assertEqual(row[::2], row[1::2])
            for gids in row[::2]:
                self.assertCountEqual([lengths[g] for g in gids], [384, 256])
                seen.extend(gids)
        self.assertCountEqual(seen, lengths.keys())

    def test_pipeline_balances_tail_without_extra_rounds(self):
        sched = self._scheduler(dp=2, cp=2, steps=2, vpp_group=2)
        sched.strategy = 'bfd_pipeline'
        lengths = dict.fromkeys(range(36), 20)
        steps = sched._assign_window(sched._bfd_pack(lengths.items()), lengths)
        self.assertEqual([len(step) for step in steps], [2, 2])
        rows = [row for step in steps for row in step]
        self.assertTrue(all(row[::2] == row[1::2] for row in rows))
        bins = [gids for row in rows for gids in row[::2]]
        self.assertEqual(sorted(map(len, bins)), [4] * 4 + [5] * 4)
        self.assertEqual(sorted(g for gids in bins for g in gids), list(range(36)))

    def test_pipeline_avoids_one_group_tail_at_cost_cliff(self):
        sched = self._scheduler(vpp_group=2)
        sched.strategy = 'bfd_pipeline'
        lengths = dict(enumerate([100] * 16 + [51] * 4))
        steps = sched._assign_window(sched._bfd_pack(lengths.items()), lengths)
        self.assertEqual([len(step) for step in steps], [4, 6])

    def test_pipeline_keeps_bfd_when_least_loaded_bin_overflows(self):
        sched = self._scheduler(dp=2, steps=1)
        sched.strategy = 'bfd_pipeline'
        # LPT reaches 80+90 with a 30-token document left.
        lengths = dict(enumerate([50, 50, 40, 30, 30]))
        bins = sched._bfd_pack(lengths.items())
        self.assertEqual(sched._assign_window(bins, lengths), [[[[0, 1], [2, 3, 4]]]])

    def test_groups_neighboring_costs_within_step(self):
        scheduler = self._scheduler()
        lengths = dict(enumerate([90, 89, 88, 87, 20, 19, 18, 17]))
        steps = scheduler._assign_window([[gid] for gid in lengths], lengths)
        self.assertEqual(steps, [[[[0], [1]], [[3], [2]]], [[[4], [5]], [[7], [6]]]])

    def test_step_partition_moves_cut_to_cost_gap(self):
        scheduler = self._scheduler(dp=1)
        # Count-based splitting leaves the 9-to-3 gap inside step 1.
        lengths = dict(enumerate([10, 10, 9, 9, 3, 3]))
        steps = scheduler._assign_window([[gid] for gid in lengths], lengths)
        self.assertEqual(steps, [[[[0]], [[1]], [[2]], [[3]]], [[[4]], [[5]]]])

    def test_step_partition_respects_vpp_block_endpoints(self):
        scheduler = self._scheduler(dp=1, vpp_group=2)
        lengths = dict(enumerate([10, 10, 9, 9, 3, 3]))
        steps = scheduler._assign_window([[gid] for gid in lengths], lengths)
        self.assertEqual([len(step) for step in steps], [4, 2])
        # Even a single aligned block can contain unequal microbatches.
        self.assertEqual(scheduler._step_boundaries([100, 9], [81, 4], 2), [0, 1, 2])

    def test_replica_cut_includes_light_bins(self):
        lengths = dict(enumerate([5, 4, 4, 3, 3, 2, 2, 1]))
        bins = [[gid] for gid in lengths]
        scheduler = self._scheduler()
        old = scheduler._assign_window(bins, lengths)
        scheduler.strategy = 'bfd_replica'
        new = scheduler._assign_window(bins, lengths)
        self.assertEqual([len(step) for step in old], [2, 2])
        self.assertEqual([len(step) for step in new], [3, 1])
        self.assertCountEqual(
            [gid for step in new for row in step for cell in row for gid in cell], lengths.keys()
        )

    def test_replica_cut_preserves_pipeline_depth_when_feasible(self):
        scheduler = self._scheduler(dp=1)
        scheduler.strategy = 'bfd_replica'
        scheduler.pp_size = 3
        lengths = dict(enumerate([100, 10, 10, 10, 10, 10]))
        steps = scheduler._assign_window([[gid] for gid in lengths], lengths)
        self.assertEqual([len(step) for step in steps], [3, 3])

    def test_refine_moves_whole_document_without_adding_rounds(self):
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        scheduler = WindowBalancedScheduler(10, 2, 2, None, strategy='bfd_refine')
        lengths = {0: 8, 1: 2, 2: 6}
        # Both CP siblings start with identical bin membership.
        original = [[[0, 1], [0, 1], [2], [2]]]
        result = scheduler._refine_step(original, lengths)
        self.assertEqual(result, [[[0], [0], [2, 1], [2, 1]]])
        self.assertEqual(original[0][0], [0, 1])

    def test_refine_rejects_capacity_and_metadata_overflow(self):
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        scheduler = WindowBalancedScheduler(10, 1, 2, None, max_num_seqs=2, strategy='bfd_refine')
        original = [[[0, 1], [2, 3]]]
        # At full physical capacity and document count on both replicas, only
        # equal-size swaps fit, and those cannot improve these scores.
        self.assertEqual(scheduler._refine_step(original, {0: 8, 1: 2, 2: 5, 3: 5}), original)

    def test_dsv4_contiguous_intersects_the_packed_stream(self):
        from megatron.core.datasets.cost_models import DSv4ContiguousCostModel

        model = DSv4ContiguousCostModel((0, 4, 128), window=3, index_topk=2, token_weight=7)
        lengths = [12, 256, 8]
        work = [
            3 * (7 + min(q + 1, 3)) + min((q + 1) // 4, 2) + (q + 1) // 4 + (q + 1) // 128
            for length in lengths
            for q in range(length)
        ]
        for rank in range(2):
            self.assertEqual(
                model.bin_cost(lengths, rank, 2), sum(work[rank * 138 : (rank + 1) * 138])
            )
        self.assertNotEqual(model.bin_cost(lengths, 0, 2), model.bin_cost(lengths, 1, 2))

    def test_dsv4_bfd_lane_cost_matches_native_attention_indices(self):
        import torch

        from megatron.core.datasets.cost_models import DSv4ContiguousCostModel
        from megatron.core.transformer.experimental_attention_variant.csa_utils.packed_layout import (
            _build_attention_indices,
        )

        scheduler = self._scheduler(cp=2)
        lengths = {0: 144, 1: 16, 2: 8}
        [gids] = scheduler._bfd_pack(list(lengths.items()))
        seqlens = [lengths[gid] for gid in gids]
        cu = torch.tensor([0, *seqlens], dtype=torch.int32).cumsum(0, dtype=torch.int32)
        width = sum(seqlens) // 2
        for ratio in (0, 4, 128):
            # Dense compressed-key retrieval: no indexer work in this check.
            model = DSv4ContiguousCostModel((ratio,), window=12, index_topk=None, token_weight=0)
            compressed = [length // ratio if ratio else 0 for length in seqlens]
            cu_compressed = torch.tensor([0, *compressed], dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            for rank in range(2):
                _, visible, _, _ = _build_attention_indices(
                    cu,
                    rank * width,
                    width,
                    12 if rank else 0,
                    12,
                    ratio,
                    max(compressed),
                    cu_seqlens_compressed=cu_compressed,
                    seq_to_rank_row=torch.arange(sum(compressed), dtype=torch.int32),
                    compressed_rows=sum(compressed),
                )
                self.assertEqual(model.bin_cost(seqlens, rank, 2), int(visible.sum()))

    def test_no_padding_to_equal_step_counts(self):
        scheduler = self._scheduler()
        lengths = dict(enumerate(range(70, 76)))
        steps = scheduler._assign_window([[gid] for gid in lengths], lengths)
        self.assertEqual([len(step) for step in steps], [2, 1])

    def test_align_multiple_splits_and_preserve_cp_groups(self):
        from megatron.core.datasets.cost_models import DSv4ContiguousCostModel
        from megatron.core.datasets.data_schedule import WindowBalancedScheduler

        lengths = dict(
            enumerate(
                [
                    960,
                    640,
                    384,
                    256,
                    192,
                    128,
                    896,
                    704,
                    448,
                    320,
                    256,
                    128,
                    960,
                    768,
                    512,
                    384,
                    192,
                    128,
                    832,
                    704,
                    448,
                    320,
                    192,
                    128,
                    896,
                    768,
                    512,
                    320,
                    192,
                    128,
                    832,
                    640,
                    384,
                    320,
                    192,
                    128,
                ]
            )
        )
        scheduler = WindowBalancedScheduler(
            512,
            2,
            3,
            2,
            window_steps=2,
            pp_size=2,
            cost_model=DSv4ContiguousCostModel((0, 4, 128), 128, 32, 8),
            pad_sequences=True,
        )
        bins = scheduler._bfd_pack(list(lengths.items()))
        self.assertEqual(len(bins), 16)
        steps = scheduler._assign_window(bins, lengths)
        self.assertEqual([len(step) for step in steps], [4, 2])
        seen = []
        for step in steps:
            for row in step:
                self.assertEqual(len(row), 6)
                self.assertEqual(row[::2], row[1::2])
                for gids in row[::2]:
                    self.assertTrue(gids)
                    self.assertLessEqual(sum(lengths[g] for g in gids), 1024)
                    seen.extend(gids)
        self.assertCountEqual(seen, lengths.keys())

    def test_align_vpp_and_share_bins_only_with_cp_siblings(self):
        scheduler = self._scheduler(cp=2, vpp_group=2)
        lengths = dict(enumerate([10] * 12))
        steps = scheduler._assign_window(scheduler._bfd_pack(list(lengths.items())), lengths)
        seen = []
        self.assertEqual([len(step) for step in steps], [2, 2])
        for step in steps:
            for row in step:
                self.assertTrue(all(row))
                self.assertEqual(row[::2], row[1::2])
                seen.extend(gid for gids in row[::2] for gid in gids)
        self.assertCountEqual(seen, lengths.keys())

    def test_uses_slowest_static_cp_lane_for_cost(self):
        from megatron.core.datasets.cost_models import FullAttentionCostModel

        scheduler = self._scheduler(cp=4)
        scheduler.cost_model = FullAttentionCostModel(cp_layout='contiguous')
        self.assertEqual(scheduler._bin_cost([0], {0: 8}), 28)

    def test_rejects_too_few_samples_without_creating_empty_bins(self):
        with self.assertRaisesRegex(ValueError, "need 4 bins"):
            self._scheduler()._assign_window([[0, 1, 2]], {0: 10, 1: 10, 2: 10})

    def test_does_not_exceed_capacity_to_merge_tiny_bin(self):
        self.assertEqual(self._scheduler()._bfd_pack([(0, 100), (1, 8)]), [[0], [1]])

    def test_public_config_accepts_static_window_and_rejects_dynamic_cp(self):
        from megatron.core.model_parallel_config import ModelParallelConfig

        kwargs = dict(
            sequence_packing_scheduler='window_balanced',
            max_seqlen_per_dp_cp_rank=100,
            packing_window_steps=2,
        )
        self.assertTrue(ModelParallelConfig(**kwargs).variable_seq_lengths)
        with self.assertRaisesRegex(ValueError, "Dynamic context parallelism requires"):
            ModelParallelConfig(**kwargs, dynamic_context_parallel=True, context_parallel_size=2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
