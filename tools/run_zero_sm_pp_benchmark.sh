#!/usr/bin/env bash
# Launch one PP benchmark arm. Use the same node allocation for both arms.
set -euo pipefail

recipe=${1:?Specify dsv4-smoke, moe-smoke, moe-proxy, moe-proxy-32, qwen3-next-proxy, or qwen3-next}
arm=${2:?Specify two_sided or one_sided}
cd "$(dirname "${BASH_SOURCE[0]}")/.."

p2p=()
architecture=()
case "$arm" in
    two_sided) ;;
    one_sided) p2p+=(--use-symmetric-memory-p2p) ;;
    *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac

case "$recipe" in
    dsv4-smoke)
        # Reduced DSv4 hybrid attention + mHC + MoE, randomly initialized.
        gpus=8 pp=4 ep=2 seq=512 gbs=16
        layers=8 hidden=512 ffn=1024 heads=8 channels=64 groups=1 vocab=4096
        experts=8 expert_ffn=256 topk=2
        layout=()
        moe=(--moe-token-dispatcher-type alltoall --no-gradient-accumulation-fusion)
        architecture=(
            --experimental-attention-variant dsv4_hybrid --multi-latent-attention
            --q-lora-rank 64 --kv-lora-rank 64 --qk-head-dim 64
            --qk-pos-emb-head-dim 32 --v-head-dim 64
            --csa-compress-ratios 0 0 4 128 4 128 4 128 --csa-window-size 128
            --dsa-indexer-n-heads 8 --dsa-indexer-head-dim 64 --dsa-indexer-topk 8
            --dsa-indexer-loss-coeff 0 --dsa-kernel-backend none
            --enable-hyper-connections --num-residual-streams 4
            --mhc-sinkhorn-iterations 20 --no-rope-fusion
        )
        export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
        ;;
    qwen3-next|qwen3-next-proxy)
        # The paper's artifact uses this standard-GQA proxy for Qwen3-Next.
        gpus=64 pp=8 ep=8 seq=4096 gbs=64
        layers=48 hidden=2048 ffn=5632 heads=16 channels=256 groups=2 vocab=32768
        experts=512 expert_ffn=512 topk=10
        if [[ "$recipe" == qwen3-next-proxy ]]; then
            # Two 8-GPU Hopper nodes. Keep PP8, VPP2, GA8 and 16 MiB PP messages;
            # reduce experts for EP2 and retain the default contiguous EP rank order.
            gpus=16 ep=2 gbs=16 experts=64
        fi
        layout=(--decoder-first-pipeline-num-layers 6 --decoder-last-pipeline-num-layers 6)
        moe=(
            --moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep
            --moe-hybridep-num-sms 32 --moe-permute-fusion
            --moe-expert-capacity-factor 1.0 --moe-pad-expert-input-to-capacity
            --moe-router-force-load-balancing
            --recompute-granularity selective --use-nccl-ub --moe-layer-freq '([1]*48)'
        )
        if [[ "$recipe" == qwen3-next-proxy ]]; then
            # The Hopper test environment does not provide Apex's fused weight-gradient extension.
            moe+=(--no-gradient-accumulation-fusion)
            export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
        else
            export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
        fi
        export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
        export TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=0
        # Match the artifact's collective paths for both PP arms.
        ag=AllGather_LL,AllGather_LLMC,AllGather_TmaST,AllGather_ST
        ag+=,AllGather_TmaSTMC,AllGather_STMC,AllGather_RailRing_LsaSTMC
        rs=ReduceScatter_LL,ReduceScatter_TmaLD,ReduceScatter_LD,ReduceScatter_LDMC
        rs+=,ReduceScatter_RailA2A_LsaLD,ReduceScatter_RailA2A_LsaLDMC
        ar=AllReduce_AGxLL_R,AllReduce_AGxLLMC_R,AllReduce_RSxLD_AGxST
        ar+=,AllReduce_RSxLDMC_AGxSTMC,AllReduce_RSxTmaLD_AGxTmaST
        export NCCL_WIN_ENABLE=1 NCCL_NVLS_ENABLE=1 NCCL_CTA_POLICY=DEFAULT
        export NCCL_SYM_CE_THRESHOLD=1125899906842624 NCCL_SYM_KERNEL="^${ag},${rs},${ar}"
        ;;
    moe-proxy|moe-proxy-32)
        # Match the paper recipe's PP depth, accumulation and PP message size on 16 GPUs.
        gpus=16 pp=8 ep=2 seq=4096 gbs=16
        layers=48 hidden=2048 ffn=5632 heads=16 channels=256 groups=2 vocab=32768
        experts=16 expert_ffn=512 topk=4
        if [[ "$recipe" == moe-proxy-32 ]]; then
            gpus=32 ep=4 gbs=32
        fi
        layout=(--decoder-first-pipeline-num-layers 6 --decoder-last-pipeline-num-layers 6)
        moe=(--moe-token-dispatcher-type alltoall --no-gradient-accumulation-fusion)
        export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
        ;;
    moe-smoke)
        # Same combined 1F1B hooks on one 8-GPU host, with the NCCL all-to-all dispatcher.
        gpus=8 pp=4 ep=2 seq=512 gbs=16
        layers=8 hidden=512 ffn=1536 heads=8 channels=64 groups=2 vocab=4096
        experts=8 expert_ffn=256 topk=2
        layout=()
        moe=(--moe-token-dispatcher-type alltoall --no-gradient-accumulation-fusion)
        export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-32}
        ;;
    *) echo "Unknown recipe: $recipe" >&2; exit 2 ;;
esac

attention=(--group-query-attention --num-query-groups "$groups")
if [[ "$recipe" == dsv4-smoke ]]; then
    attention=()
fi

local_gpus=${GPUS_PER_NODE:-8}
nodes=${NNODES:-1}
if (( nodes * local_gpus != gpus )); then
    echo "$recipe requires $gpus GPUs across NNODES * GPUS_PER_NODE" >&2
    exit 2
fi
if (( nodes == 1 )); then
    rendezvous=(--standalone)
else
    rendezvous=(
        --nnodes "$nodes" --node-rank "${NODE_RANK:-${SLURM_NODEID:?}}"
        --master-addr "${MASTER_ADDR:?}" --master-port "${MASTER_PORT:?}"
    )
fi

python=(uv run python)
if [[ -n ${PYTHON:-} ]]; then
    python=("$PYTHON")
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

exec "${python[@]}" -m torch.distributed.run "${rendezvous[@]}" --nproc-per-node "$local_gpus" \
    pretrain_gpt.py \
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size "$pp" \
    --num-virtual-stages-per-pipeline-rank 2 --expert-model-parallel-size "$ep" \
    --expert-tensor-parallel-size 1 --overlap-moe-expert-parallel-comm --delay-wgrad-compute \
    --num-layers "$layers" --hidden-size "$hidden" --ffn-hidden-size "$ffn" \
    --num-attention-heads "$heads" --kv-channels "$channels" "${attention[@]}" \
    --seq-length "$seq" --max-position-embeddings "$seq" --micro-batch-size 1 --global-batch-size "$gbs" \
    --num-experts "$experts" --moe-ffn-hidden-size "$expert_ffn" --moe-router-topk "$topk" \
    --moe-grouped-gemm --moe-router-dtype fp32 \
    --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3 \
    --normalization RMSNorm --norm-epsilon 1e-6 --swiglu \
    --untie-embeddings-and-output-weights --position-embedding-type rope --rotary-base 1000000 \
    --transformer-impl transformer_engine --attention-backend flash --disable-bias-linear --bf16 \
    --attention-dropout 0 --hidden-dropout 0 --use-distributed-optimizer \
    --overlap-grad-reduce --overlap-param-gather --ddp-bucket-size 40000000 \
    --lr 1e-5 --min-lr 1e-6 --lr-decay-style cosine --lr-warmup-iters 0 \
    --weight-decay 0.1 --clip-grad 1 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02 \
    --mock-data --tokenizer-type NullTokenizer --vocab-size "$vocab" --split 100,0,0 \
    --no-create-attention-mask-in-dataloader --num-workers 0 --seed 1234 --enable-experimental \
    --train-iters "${ITERS:-100}" --eval-iters 0 --eval-interval 100000 \
    --log-interval "${LOG_INTERVAL:-10}" --log-throughput --timing-log-level 0 \
    "${layout[@]}" "${moe[@]}" "${architecture[@]}" "${p2p[@]}" "${@:3}"
