# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core import ModelParallelConfig
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel.schedules import forward_backward_pipelining_with_interleaving
from tests.unit_tests.test_utilities import Utils


def test_symmetric_p2p_rejects_variable_shapes():
    with pytest.raises(ValueError, match="fixed-shape"):
        ModelParallelConfig(
            pipeline_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            use_symmetric_memory_p2p=True,
            variable_seq_lengths=True,
            overlap_p2p_comm=True,
            batch_p2p_comm=False,
        )


class _Stage(torch.nn.Module):
    def __init__(self, config, vp_stage):
        super().__init__()
        self.config = config
        self.model_type = ModelType.encoder_or_decoder
        self.vp_stage = vp_stage
        self.input_tensor = None
        self.weight = torch.nn.Parameter(torch.full((4,), 0.9, device='cuda'))

    def set_input_tensor(self, tensors):
        self.input_tensor = tensors[0]


@pytest.mark.parametrize("pp_size", [2, 4])
@pytest.mark.parametrize("warmup_flush", [False, True])
@pytest.mark.parametrize("backward_slots", [0, 2])
def test_symmetric_p2p_matches_two_sided(pp_size, warmup_flush, backward_slots):
    from torch.distributed import _symmetric_memory as symm_mem

    if (
        not torch.cuda.is_available()
        or not hasattr(symm_mem, 'put_signal')
        or not hasattr(symm_mem, 'wait_signal')
        or Utils.world_size < pp_size
        or Utils.world_size % pp_size
    ):
        pytest.skip('Requires a compatible NCCL RMA PyTorch build and PP group size')

    Utils.initialize_model_parallel(
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=2,
        use_symmetric_memory_p2p=True,
        symmetric_p2p_backward_slots=backward_slots,
        distributed_timeout_minutes=1,
    )

    def forward_step(data, model):
        value = model.input_tensor if model.input_tensor is not None else next(data)
        output = value * model.weight

        def loss(output_tensor):
            value = output_tensor.square().mean()
            return value, {'loss': value.detach()}

        return output, loss

    def run(use_symmetric):
        config = ModelParallelConfig(
            pipeline_model_parallel_size=pp_size,
            virtual_pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            overlap_p2p_comm=True,
            batch_p2p_comm=False,
            overlap_p2p_comm_warmup_flush=warmup_flush,
            deallocate_pipeline_outputs=True,
            use_symmetric_memory_p2p=use_symmetric,
            symmetric_p2p_backward_slots=backward_slots if use_symmetric else 0,
        )
        config.hidden_size = 4
        model = [_Stage(config, vp_stage) for vp_stage in range(2)]
        results = []
        for step in range(2):
            for chunk in model:
                chunk.zero_grad(set_to_none=True)
            num_microbatches = 2 * pp_size
            data = [
                iter(
                    torch.full((2, 1, 4), 0.1 * (step + i + 1), device='cuda')
                    for i in range(num_microbatches)
                )
                for _ in model
            ]
            losses = forward_backward_pipelining_with_interleaving(
                forward_step_func=forward_step,
                data_iterator=data,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=2,
                micro_batch_size=1,
            )
            results.append(
                ([chunk.weight.grad for chunk in model], [item['loss'] for item in losses])
            )
        # The model owns the registered transport. Finish device work before this
        # local model and its NCCL windows can be released between the two arms.
        torch.cuda.synchronize()
        return results

    try:
        # Keep consecutive steps asynchronous so a host copy cannot mask slot reuse hazards.
        two_sided = run(False)
        symmetric = run(True)
        torch.testing.assert_close(symmetric, two_sided, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()
