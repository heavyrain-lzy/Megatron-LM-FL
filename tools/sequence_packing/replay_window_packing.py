# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay the indexed SFT benchmark on CPU. Report physical work, never GPU time."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from megatron.core.datasets.cost_models import DSv4ContiguousCostModel, FullAttentionCostModel
from megatron.core.datasets.data_schedule import (
    DefaultDynamicCPScheduler,
    DpBalancedScheduler,
    WindowBalancedScheduler,
)


def replay(config, source, strategy):
    """Match single dataloader, MBS=TP=1, static or dynamic CP, no VPP or warmup."""
    cp, pp = config['cp'], config['pp']
    dp = config['gpus'] // (cp * pp)
    count, gbs = config['measure_steps'], config['gbs']
    dynamic = strategy == 'dcp'
    single = strategy in ('baseline', 'dcp')
    window = 1 if single else config['window_steps']
    tokens = [source[i % len(source)] for i in range(count * gbs)]
    alignment = 128 if config['model'] == 'dsv4' else 32
    capacity = config['seq_length'] // (cp * alignment) * alignment
    args = (capacity, cp, dp, None)
    # VarlenDataset pads each input for the largest possible runtime CP group.
    divisor = 2 * dp * cp if dynamic else (2 * cp if cp > 1 else 1)
    group_counts = Counter()
    if single:
        cls = DefaultDynamicCPScheduler if dynamic else DpBalancedScheduler
        scheduler = cls(*args, pad_sequences=True)
    else:
        cost = FullAttentionCostModel()
        if config['model'] == 'dsv4':
            cost = DSv4ContiguousCostModel(
                (0, 0, 4, 0, 128, 0) * (config['layers'] // 6), 128, None, 3 * config['hidden_size']
            )
        scheduler = WindowBalancedScheduler(
            *args, pad_sequences=True, cost_model=cost, strategy=strategy, pp_size=pp
        )
    rows, rounds, step_ranges = [], [], []
    for start in range(0, count, window):
        n = min(window, count - start)
        pool = tokens[start * gbs : (start + n) * gbs]
        ordered = [length for d in range(dp) for length in pool[d::dp]]
        lengths = {i: length + (-length % divisor) for i, length in enumerate(ordered)}
        if single:
            steps = [scheduler.get_groups_and_subsamples(list(lengths.items()))]
        else:
            steps = scheduler.plan_window(lengths, n)
        seen = []
        for step in steps:
            rounds.append(len(step))
            sizes = []
            for row in step:
                loads = []
                # The production plan repeats identical document IDs on all CP siblings.
                for gids, runtime_cp in Counter(map(tuple, row)).items():
                    assert gids and (dynamic or runtime_cp == cp)
                    group_counts[runtime_cp] += 1
                    seen.extend(gids)
                    size = sum(lengths[g] for g in gids)
                    assert size % runtime_cp == 0
                    local = size // runtime_cp
                    padded = local + (-local % alignment)
                    assert padded <= capacity
                    loads.extend([padded] * runtime_cp)
                rows.append(loads)
                sizes.extend(loads)
            step_ranges.append((min(sizes), max(sizes)))
        assert sorted(seen) == list(range(len(pool)))
    # Static-only reports historically use dp_round_gap. With DCP the units
    # being compared are physical ranks, not persistent DP replicas.
    static_report = config['model'] == 'dsv4'
    gap_name = 'dp_round_gap' if static_report else 'rank_round_gap'
    return {
        'input_tokens': sum(tokens),
        'physical_tokens': sum(map(sum, rows)),
        'rounds': rounds,
        **({} if static_report else {'cp_groups': dict(sorted(group_counts.items()))}),
        gap_name: 1 - sum(map(min, rows)) / sum(map(max, rows)),
        'within_step_gap': 1
        - sum(lo for lo, hi in step_ranges) / sum(hi for lo, hi in step_ranges),
        'steps_below_pp': sum(n < pp for n in rounds),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument(
        "--indexed-sft", type=Path, help="Override the input JSONL with a length field per line"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    source = args.indexed_sft or cfg.get("indexed_sft")
    if cfg["warmup_steps"] or not source:
        parser.error('Requires an indexed SFT job with no excluded warmup')
    with open(source, encoding='utf-8') as stream:
        lengths = [json.loads(line)['length'] for line in stream]
    if not lengths or not 0 < min(lengths) <= max(lengths) <= cfg['seq_length']:
        parser.error('Supply post-tokenization lengths matching the benchmark sequence limit')
    strategies = ('baseline', 'dcp' if cfg['model'] == 'gpt' else 'bfd', 'bfd_pipeline')
    results = {k: replay(cfg, lengths, k) for k in strategies}
    if cfg['model'] == 'gpt':
        # Hold the cost model, group sizes and assignment policy fixed.
        results['pipeline_single_step'] = replay(dict(cfg, window_steps=1), lengths, 'bfd_pipeline')
    json.dump(results, sys.stdout)
    sys.stdout.write("\n")
