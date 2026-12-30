# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare whole training jobs with native GPT or hybrid model entry points."""

import argparse
import ipaddress
import json
import os
import random
import runpy
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _emit(message):
    """Write a line for the parent process or the interactive CLI."""
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def summarize_trace(ranks):
    """Aggregate over the whole job, weighting gaps by elapsed work (TP=1, no VPP)."""
    spans = busy = dp_tail = dp_max = pp_tail = pp_max = 0.0
    round_tail = round_max = step_tail = step_max = 0.0
    rounds = []
    for steps in zip(*(rank['steps'] for rank in ranks), strict=True):
        replicas = {}
        stages = {}
        by_pp = {}
        n = len(steps[0]['forward'])
        rounds.append(n)
        for rank, step in zip(ranks, steps):
            if not n or len(step['forward']) != n or len(step['backward']) != n:
                raise ValueError('Incomplete or misaligned pipeline trace')
            times = [f + b for f, b in zip(step['forward'], step['backward'])]
            spans += step['span']
            busy += sum(times)
            # Compare physical ranks on the same PP stage even when DCP
            # changes the CP group membership between rounds.
            by_pp.setdefault(rank['pp'], []).append(times)
            step_tail += max(times) - min(times)
            step_max += max(times)
            replicas.setdefault((rank['pp'], rank['cp']), []).append(times)
            stages.setdefault((rank['dp'], rank['cp']), []).append(sum(times))
        for group in by_pp.values():
            for row in zip(*group):
                round_tail += max(row) - min(row)
                round_max += max(row)
        for group in replicas.values():
            for row in zip(*group):
                dp_tail += max(row) - min(row)
                dp_max += max(row)
        for totals in stages.values():
            pp_tail += max(totals) - min(totals)
            pp_max += max(totals)
    return {
        'rounds': rounds,
        'dp_round_gap': dp_tail / dp_max,
        'rank_round_gap': round_tail / round_max,
        'rank_within_step_gap': step_tail / step_max,
        'pp_stage_gap': pp_tail / pp_max,
        'outside_fb_fraction': 1 - busy / spans,
        'outside_fb_ms_per_rank': (spans - busy) / len(ranks),
    }


def worker():
    """Measure a training run and emit one machine-readable record from rank zero."""
    import torch
    import torch.distributed as dist

    from megatron.training import training

    warmup = int(os.environ['PACKING_WARMUP'])
    measured = int(os.environ['PACKING_MEASURE'])
    original_step = training.train_step
    original_stats = training.set_seqlen_stats_in_iteration
    meters = {'samples': 0, 'tokens': 0, 'microbatches': 0, 'steps': 0}
    current_tokens = 0
    start = None
    trace_enabled = os.environ.get('PACKING_TRACE') == '1'
    phase_events = None
    traces = []

    from megatron.core import parallel_state as mpu
    from megatron.core.pipeline_parallel import schedules

    # Save local loss denominators without synchronizing the CPU per microbatch.
    supervised = []
    original_forward = schedules.forward_step

    def count_tokens(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        if start is not None and mpu.is_pipeline_last_stage():
            supervised.append(result[1].detach())
        return result

    schedules.forward_step = count_tokens

    if trace_enabled:

        def capture(function, phase):
            def traced(*args, **kwargs):
                if phase_events is None:
                    return function(*args, **kwargs)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                result = function(*args, **kwargs)
                end.record()
                phase_events[phase].append((begin, end))
                return result

            return traced

        schedules.forward_step = capture(schedules.forward_step, 'forward')
        schedules.backward_step = capture(schedules.backward_step, 'backward')

    def collect_stats(tokens, squared_lengths):
        nonlocal current_tokens
        current_tokens = tokens
        return original_stats(tokens, squared_lengths)

    def timed_step(*args, **kwargs):
        nonlocal start, phase_events
        index = kwargs['iteration']
        if index == warmup:
            torch.cuda.synchronize()
            dist.barrier()
            start = time.perf_counter()
        if trace_enabled and index >= warmup:
            phase_events = {'forward': [], 'backward': [], 'span': []}
            args = (*args[:6], capture(args[6], 'span'), *args[7:])
        result = original_step(*args, **kwargs)
        if phase_events is not None:
            traces.append(phase_events)
            phase_events = None
        if index >= warmup:
            if result[1] or result[2] or result[3]:
                raise RuntimeError('The optimizer update was skipped or training exited')
            meters['samples'] += result[8]
            meters['tokens'] += int(current_tokens)
            meters['microbatches'] += result[9]
            meters['steps'] += 1
        if index + 1 == warmup + measured:
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter() - start, device='cuda', dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            total = torch.zeros((), device='cuda', dtype=torch.long)
            if supervised:
                total = torch.stack(supervised).sum().to('cuda')
            dist.all_reduce(total)
            meters['supervised_tokens'] = int(total)
            if dist.get_rank() == 0:
                meters['seconds'] = elapsed.item()
                _emit('PACKING_RESULT ' + json.dumps(meters))
            if trace_enabled:
                local = {
                    'dp': mpu.get_data_parallel_rank(),
                    'pp': mpu.get_pipeline_model_parallel_rank(),
                    'cp': mpu.get_context_parallel_rank(),
                    'steps': [],
                }
                for step in traces:
                    durations = {
                        phase: [begin.elapsed_time(end) for begin, end in events]
                        for phase, events in step.items()
                    }
                    (durations['span'],) = durations['span']
                    local['steps'].append(durations)
                ranks = [None] * dist.get_world_size()
                dist.all_gather_object(ranks, local)
                if dist.get_rank() == 0:
                    trace = summarize_trace(ranks)
                    if len(traces) > 4 and not warmup:
                        trace['after_four_updates'] = summarize_trace(
                            [dict(rank, steps=rank['steps'][4:]) for rank in ranks]
                        )
                    _emit('PACKING_TRACE ' + json.dumps(trace))
        return result

    training.train_step = timed_step
    training.set_seqlen_stats_in_iteration = collect_stats
    entry = 'pretrain_hybrid.py' if os.environ.get('PACKING_MODEL') == 'dsv4' else 'pretrain_gpt.py'
    sys.argv = [str(REPO / entry), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name='__main__')


def run_multinode(args, env, launch_args, out, stem):
    """Start a single coordinated torchrun job over shared storage."""
    processes = []
    deadline = time.monotonic() + args.timeout
    per_node = args.gpus // len(args.nodes)
    try:
        for node_rank, (host, devices) in enumerate(zip(args.nodes, args.node_gpus)):
            remote_env = {
                key: env[key]
                for key in (
                    'PACKING_WARMUP',
                    'PACKING_MEASURE',
                    'PACKING_TRACE',
                    'PACKING_MODEL',
                    'OMP_NUM_THREADS',
                    'CUDA_DEVICE_MAX_CONNECTIONS',
                    'NVTE_ALLOW_NONDETERMINISTIC_ALGO',
                )
            }
            remote_env.update(
                CUDA_VISIBLE_DEVICES=devices,
                PYTHONPATH=os.pathsep.join(filter(None, (str(REPO), args.worker_pythonpath))),
                NCCL_SOCKET_IFNAME=args.socket_ifname,
                GLOO_SOCKET_IFNAME=args.socket_ifname,
                TRITON_PTXAS_PATH=env.get('TRITON_PTXAS_PATH', '/usr/local/cuda/bin/ptxas'),
            )
            if 'CPATH' in env:
                remote_env['CPATH'] = env['CPATH']
            if 'TORCH_COMPILE_DISABLE' in env:
                remote_env['TORCH_COMPILE_DISABLE'] = env['TORCH_COMPILE_DISABLE']
            if args.no_ib:
                remote_env['NCCL_IB_DISABLE'] = '1'
            command = [
                'timeout',
                '--kill-after=20s',
                f'{args.timeout}s',
                'env',
                *(f'{key}={value}' for key, value in remote_env.items()),
                args.worker_python,
                '-m',
                'torch.distributed.run',
                f'--nnodes={len(args.nodes)}',
                f'--nproc-per-node={per_node}',
                f'--node-rank={node_rank}',
                f'--master-addr={args.master_addr}',
                f'--master-port={args.master_port}',
                *launch_args,
            ]
            if host != 'local':
                command = [
                    'ssh',
                    '-o',
                    'BatchMode=yes',
                    '-o',
                    'ConnectTimeout=10',
                    '--',
                    host,
                    f'cd {shlex.quote(str(REPO))} && exec {shlex.join(command)}',
                ]
            suffix = '' if node_rank == 0 else f'-node{node_rank}'
            with (out / f'{stem}{suffix}.log').open('w', encoding='utf-8') as log:
                processes.append(
                    subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                )
        while processes:
            for process in processes:
                if process.poll() not in (None, 0):
                    raise subprocess.CalledProcessError(process.returncode, process.args)
            processes = [process for process in processes if process.returncode is None]
            if processes and time.monotonic() >= deadline:
                raise TimeoutError(f'Training exceeded {args.timeout}s; logs in {out}')
            if processes:
                time.sleep(1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()


def benchmark():
    """Launch each variant and compare timings after verifying equal work."""
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--pp', type=int, default=2)
    parser.add_argument('--nodes', nargs='+', help='SSH aliases or local for each node')
    parser.add_argument('--node-gpus', nargs='+', help='Comma-separated GPU IDs per node')
    parser.add_argument('--master-addr', help='Rendezvous IPv4 address on the first node')
    parser.add_argument('--master-port', type=int, default=29562)
    parser.add_argument('--worker-python', default=sys.executable)
    parser.add_argument('--worker-pythonpath', default='')
    parser.add_argument('--socket-ifname', default='bond0')
    parser.add_argument('--no-ib', action='store_true')
    parser.add_argument('--compare-dense-cost', action='store_true')
    parser.add_argument(
        '--indexed-sft',
        type=Path,
        help='Real SFT JSONL for the same scheduler comparison (no length column required)',
    )
    parser.add_argument('--sft-tokenizer', type=Path)
    parser.add_argument('--sft-template', default='nemotron-h-aligned')
    parser.add_argument(
        '--variants',
        nargs='+',
        choices=['baseline', 'dcp', 'bfd', 'pipeline'],
        help='Run just these variants in order, alternating order between repeats.',
    )
    parser.add_argument('--compare-pipeline', action='store_true')
    parser.add_argument('--compare-refinement', action='store_true')
    parser.add_argument('--compare-replica-assignment', action='store_true')
    parser.add_argument('--recompute', action='store_true')
    parser.add_argument(
        '--trace-microbatches',
        action='store_true',
        help='Diagnostic run with CUDA events; use separate untraced runs for E2E',
    )
    parser.add_argument('--skip-single-step', action='store_true')
    parser.add_argument('--distributed-optimizer', action='store_true')
    parser.add_argument('--cp', type=int, default=1)
    parser.add_argument('--gbs', type=int, default=32)
    parser.add_argument('--dsv4-experts', type=int, default=4)
    parser.add_argument('--expert-parallel', type=int, default=1)
    parser.add_argument('--model', choices=('gpt', 'dsv4'), default='gpt')
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--hidden-size', type=int, default=256)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--seq-length', type=int, default=2048)
    parser.add_argument('--vocab-size', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--window-steps', type=int, default=4)
    parser.add_argument('--warmup-steps', type=int, default=0)
    parser.add_argument('--measure-steps', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--distribution', choices=('longtail', 'lognormal'), default='longtail')
    args = parser.parse_args()
    if args.variants and 'dcp' in args.variants and args.model == 'dsv4':
        parser.error(
            'DSv4 Hybrid Attention does not support dynamic CP. Use GPT for DCP comparisons.'
        )
    if min(args.window_steps, args.gpus, args.pp, args.cp, args.repeats, args.measure_steps) < 1:
        parser.error('sizes, repeats, and measurement length must be positive')
    if args.warmup_steps < 0 or args.warmup_steps % args.window_steps:
        parser.error('Optional warmup must cover complete windows')
    if args.gpus % (args.pp * args.cp) or args.gbs % (args.gpus // (args.pp * args.cp)):
        parser.error('GPU count must be divisible by PP×CP and GBS by DP')
    if (
        min(args.layers, args.hidden_size, args.heads, args.vocab_size, args.gbs, args.timeout) < 1
        or args.layers % args.pp
        or args.hidden_size % args.heads
        or args.seq_length < 512
        or args.seq_length % (32 * args.cp)
    ):
        parser.error(
            'Use positive model sizes, layers divisible by PP, hidden size divisible by heads, '
            'and sequence length >=512 divisible by 32×CP'
        )
    if args.nodes:
        if (
            not args.node_gpus
            or len(args.nodes) != len(args.node_gpus)
            or any(len(gpus.split(',')) * len(args.nodes) != args.gpus for gpus in args.node_gpus)
        ):
            parser.error(
                'Each node must provide the same number of GPUs and their sum must match --gpus'
            )
        try:
            ipaddress.IPv4Address(args.master_addr)
        except (ValueError, TypeError):
            parser.error('--nodes requires --master-addr as an IPv4 address')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='packing-', dir=args.output_dir)).resolve()
    _emit(f'Logs: {out}')
    total_steps = args.warmup_steps + args.measure_steps
    if args.indexed_sft:
        if (
            not args.indexed_sft.is_file()
            or not args.sft_tokenizer
            or not args.sft_tokenizer.is_dir()
        ):
            parser.error('Real SFT requires a shared JSONL and local tokenizer directory')
    else:
        rng = random.Random(args.seed)
        lengths = out / 'lengths.csv'
        count = max(4096, total_steps * args.gbs)
        if args.distribution == 'longtail':
            values = [
                (
                    rng.randrange(args.seq_length * 1600 // 2048, args.seq_length)
                    if rng.random() < 0.1
                    else rng.randrange(64, args.seq_length * 400 // 2048)
                )
                for _ in range(count)
            ]
        else:
            values = [
                min(
                    args.seq_length,
                    max(64, int(rng.lognormvariate(6.24, 0.9) * args.seq_length / 2048)),
                )
                for _ in range(count)
            ]
        lengths.write_text('\n'.join(map(str, values)), encoding='utf-8')
    case = REPO / 'tests/functional_tests/test_cases/gpt/gpt_packed_train_eval/model_config.yaml'
    fixture = yaml.safe_load(case.read_text(encoding='utf-8'))
    flags = fixture['MODEL_ARGS']
    for flag in ('--sequence-parallel', '--save-interval', '--ckpt-format'):
        flags.pop(flag, None)
    flags.update(
        {
            '--num-layers': args.layers,
            '--hidden-size': args.hidden_size,
            '--ffn-hidden-size': 4 * args.hidden_size,
            '--num-attention-heads': args.heads,
            '--seq-length': args.seq_length,
            '--max-position-embeddings': args.seq_length,
            '--vocab-size': args.vocab_size,
            '--seed': args.seed,
            '--tensor-model-parallel-size': 1,
            '--pipeline-model-parallel-size': args.pp,
            '--context-parallel-size': args.cp,
            '--global-batch-size': args.gbs,
            '--train-iters': total_steps,
            '--eval-iters': 0,
            '--rerun-mode': 'disabled',
            '--split': '100,0,0',
            '--max-seqlen-per-dp-cp-rank': args.seq_length // args.cp,
        }
    )
    if args.indexed_sft:
        flags.pop('--mock-data', None)
        flags.pop('--vocab-size', None)
        flags.update(
            {
                '--data-path': str(args.indexed_sft.resolve()),
                '--data-cache-path': str(out / 'dataset-cache'),
                '--tokenizer-type': 'SFTTokenizer',
                '--tokenizer-model': str(args.sft_tokenizer.resolve()),
                '--sft-tokenizer-prompt-format': args.sft_template,
            }
        )
    else:
        flags['--varlen-mock-dataset-config-json'] = json.dumps(
            {'mode': 'file', 'path': str(lengths)}
        )
    if args.model == 'dsv4':
        if args.cp < 2 or args.layers % 6 or args.compare_dense_cost:
            parser.error('DSv4 requires CP>=2, layers divisible by 6, and BFD-only comparisons')
        # Six HybridModel symbols per block: native window/CSA/HCA plus MoE FFNs.
        # Dense retrieval omits the learned Hadamard/top-k indexer, not the compressor.
        flags.update(
            {
                '--hybrid-layer-pattern': 'WECEHE' * (args.layers // 6),
                '--experimental-attention-variant': 'dsv4_hybrid',
                '--multi-latent-attention': True,
                '--attention-cp-layout': 'contiguous',
                '--linear-cp-layout': 'contiguous',
                '--dsa-kernel-backend': 'cudnn',
                '--csa-compress-ratios': f'[0,0,4,0,128,0]*{args.layers // 6}',
                '--v-head-dim': 512,
                '--qk-pos-emb-head-dim': 64,
                '--q-lora-rank': 128,
                '--output-projection-groups': 8,
                '--output-projection-lora-rank': 128,
                # Every CP lane must be able to send a full CSA/HCA boundary.
                '--pad-packed-seq-alignment': 128,
                '--csa-window-size': 128,
                '--csa-dense-mode': True,
                '--dsa-indexer-topk': 128,
                '--num-experts': args.dsv4_experts,
                '--expert-model-parallel-size': args.expert_parallel,
                '--moe-router-topk': 2,
                '--moe-ffn-hidden-size': args.hidden_size,
                '--disable-bias-linear': True,
                '--qk-layernorm': True,
                '--normalization': 'RMSNorm',
            }
        )
    (out / 'config.json').write_text(
        json.dumps(vars(args), default=str, indent=2), encoding='utf-8'
    )
    if args.distributed_optimizer:
        flags['--use-distributed-optimizer'] = True
    if args.recompute:
        flags.update(
            {
                '--recompute-granularity': 'full',
                '--recompute-method': 'uniform',
                '--recompute-num-layers': 1,
            }
        )
    variants = [
        ('dp_balanced', 1, 'auto', 'bfd'),
        ('window_balanced', args.window_steps, 'auto', 'bfd'),
    ]
    if args.model == 'dsv4':
        variants = [
            ('dp_balanced', 1, 'auto', 'bfd'),
            ('window_balanced', args.window_steps, 'dsv4_contiguous', 'bfd'),
        ]
    if args.model == 'gpt' and args.window_steps > 1 and not args.skip_single_step:
        variants.insert(1, ('window_balanced', 1, 'auto', 'bfd'))
    if args.compare_dense_cost:
        variants.append(('window_balanced', args.window_steps, 'dense_transformer', 'bfd'))
    if args.compare_replica_assignment:
        replica_cost = 'dsv4_contiguous' if args.model == 'dsv4' else 'auto'
        variants.append(('window_balanced', args.window_steps, replica_cost, 'bfd_replica'))
    if args.compare_refinement:
        refine_cost = 'dsv4_contiguous' if args.model == 'dsv4' else 'auto'
        variants.append(('window_balanced', args.window_steps, refine_cost, 'bfd_refine'))
    if args.compare_pipeline:
        cost = 'dsv4_contiguous' if args.model == 'dsv4' else 'auto'
        variants.append(('window_balanced', args.window_steps, cost, 'bfd_pipeline'))
    if args.variants:
        cost = 'dsv4_contiguous' if args.model == 'dsv4' else 'auto'
        choices = {
            'baseline': ('dp_balanced', 1, 'auto', 'bfd'),
            'dcp': ('default_dynamic_cp', 1, 'auto', 'bfd'),
            'bfd': ('window_balanced', args.window_steps, cost, 'bfd'),
            'pipeline': ('window_balanced', args.window_steps, cost, 'bfd_pipeline'),
        }
        variants = [choices[name] for name in args.variants]
    results = {}
    env = {**os.environ, **{key: str(value) for key, value in fixture['ENV_VARS'].items()}}
    env['PYTHONPATH'] = str(REPO) + os.pathsep + env.get('PYTHONPATH', '')
    env.update(
        PACKING_MODEL=args.model,
        PACKING_WARMUP=str(args.warmup_steps),
        PACKING_MEASURE=str(args.measure_steps),
        PACKING_TRACE=str(int(args.trace_microbatches)),
        OMP_NUM_THREADS='1',
    )
    work = None
    for repeat in range(args.repeats):
        for name, window, cost, strategy in variants[:: (-1 if repeat % 2 else 1)]:
            label = f'{name}/{window}' + (f'/{cost}' if cost != 'auto' else '')
            if strategy != 'bfd':
                label += f'/{strategy}'
            run_flags = {
                **flags,
                '--sequence-packing-scheduler': name,
                '--dynamic-context-parallel': name == 'default_dynamic_cp',
                '--packing-window-steps': window,
                '--packing-cost-model': cost,
                '--packing-bin-strategy': strategy,
            }
            launch_args = [str(Path(__file__).resolve()), '--worker']
            for key, value in run_flags.items():
                if value is not False and value is not None:
                    launch_args.extend([key] if value is True else [key, str(value)])
            stem = label.replace('/', '-') + f'-{repeat}'
            log = out / f'{stem}.log'
            launched = time.perf_counter()
            if args.nodes:
                run_multinode(args, env, launch_args, out, stem)
            else:
                command = [
                    sys.executable,
                    '-m',
                    'torch.distributed.run',
                    '--standalone',
                    f'--nproc-per-node={args.gpus}',
                    *launch_args,
                ]
                with log.open('w', encoding='utf-8') as stream:
                    subprocess.run(
                        command,
                        cwd=REPO,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=args.timeout,
                    )
            wall_time = time.perf_counter() - launched
            records = [
                line.removeprefix('PACKING_RESULT ')
                for line in log.read_text().splitlines()
                if line.startswith('PACKING_RESULT ')
            ]
            if len(records) != 1:
                raise RuntimeError(f'Missing or duplicate timing record in {log}')
            record = json.loads(records[0])
            record['launch_to_exit_seconds'] = wall_time
            if args.trace_microbatches:
                traces = [
                    line.removeprefix('PACKING_TRACE ')
                    for line in log.read_text().splitlines()
                    if line.startswith('PACKING_TRACE ')
                ]
                if len(traces) != 1:
                    raise RuntimeError(f'Missing or duplicate microbatch trace in {log}')
                record['trace'] = json.loads(traces[0])
            actual = tuple(
                record[key] for key in ('steps', 'samples', 'tokens', 'supervised_tokens')
            )
            if (
                actual[3] <= 0
                or actual[:2] != (args.measure_steps, args.measure_steps * args.gbs)
                or (work is not None and actual != work)
            ):
                raise RuntimeError(f'Unequal work: {actual} versus {work}; see {log}')
            work = actual
            results.setdefault(label, []).append(record)
            (out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
            _emit(f'{label}: {record}')
    first = next(iter(results.values()))
    baseline = statistics.median(r['seconds'] for r in first)
    baseline_wall = statistics.median(r['launch_to_exit_seconds'] for r in first)
    for variant, records in results.items():
        wall = statistics.median(r['launch_to_exit_seconds'] for r in records)
        elapsed = statistics.median(r['seconds'] for r in records)
        # The job time includes warmup, while the token counters exclude it.
        throughput = '' if args.warmup_steps else f'{work[3] / wall:,.0f} supervised token/s, '
        _emit(
            f'{variant} launch to exit {wall:.3f}s, {throughput}'
            f'{100 * (1 - wall / baseline_wall):+.1f}% time reduction vs first variant'
        )
        _emit(
            f'{variant} measured training {elapsed:.3f}s, {work[2] / elapsed:,.0f} real token/s, '
            f'{work[3] / elapsed:,.0f} supervised token/s, '
            f'{100 * (1 - elapsed / baseline):+.1f}% time reduction vs first variant'
        )


if __name__ == '__main__':
    worker() if sys.argv[1:2] == ['--worker'] else benchmark()
