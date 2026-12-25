# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""NCCL one-sided transport for fixed-shape interleaved pipeline training."""

import torch
import torch.distributed as dist

from megatron.core.utils import nvtx_decorator, nvtx_range_pop, nvtx_range_push


class _EventWork:
    """Insert a dependency on this operation, not on subsequent work on its stream."""

    def __init__(self, stream: torch.cuda.Stream, tensor: torch.Tensor | None = None):
        self._event = stream.record_event()
        self._tensor = tensor

    @nvtx_decorator("pp.rma.recv_ready_dependency")
    def wait(self) -> None:
        stream = torch.cuda.current_stream()
        stream.wait_event(self._event)
        if self._tensor is not None:
            self._tensor.record_stream(stream)


class _Direction:
    def __init__(
        self, symm_mem, group, shape, dtype, device, send_peer, recv_peer, slot_limit=0, reuse_group=None
    ):
        self.slot_limit = slot_limit
        self.symm_mem = symm_mem
        self.group = group
        self.send_peer = send_peer
        self.recv_peer = recv_peer
        self.send_stream = torch.cuda.Stream(device=device)
        self.recv_stream = torch.cuda.Stream(device=device)
        self.staging = symm_mem.empty(shape, dtype=dtype, device=device)
        # staging_handle is never referenced directly after this line, but it keeps
        # staging registered in the NCCL window for the lifetime of this _Direction.
        # put_signal reads staging as a local source; the registration must stay live.
        self.staging_handle = symm_mem.rendezvous(self.staging, group=group)
        # NCCL counts signals independently from the payload. Keep the payload source
        # separate from the destination because both neighbors can acknowledge concurrently.
        # Every symmetric-memory buffer that participates in put_signal or wait_signal
        # must be registered via rendezvous, whether it is read locally (source) or
        # written remotely (destination). The destination buffers are referenced only
        # through their handles after rendezvous; the Python variables keep them alive
        # so the NCCL window registration is not freed prematurely.
        self.ack_source = symm_mem.empty((1,), dtype=torch.int64, device=device)
        self.ack_source_handle = symm_mem.rendezvous(self.ack_source, group=group)
        self.ack_source.zero_()
        self.ack_destination = symm_mem.empty((1,), dtype=torch.int64, device=device)
        self.ack_handle = symm_mem.rendezvous(self.ack_destination, group=group)
        self.ack_destination.zero_()
        if slot_limit:
            assert reuse_group is not None
            self.reuse_source = symm_mem.empty((1,), dtype=torch.int64, device=device)
            self.reuse_source_handle = symm_mem.rendezvous(self.reuse_source, group=reuse_group)
            self.reuse_source.zero_()
            self.reuse_destination = symm_mem.empty((1,), dtype=torch.int64, device=device)
            self.reuse_handle = symm_mem.rendezvous(self.reuse_destination, group=reuse_group)
            self.reuse_destination.zero_()
        self.slots = []
        self.send_index = 0
        self.recv_index = 0

    def begin_step(self, capacity):
        if self.slot_limit:
            capacity = min(capacity, self.slot_limit)
        while len(self.slots) < capacity:
            slot = self.symm_mem.empty(
                self.staging.shape, dtype=self.staging.dtype, device=self.staging.device
            )
            self.slots.append((slot, self.symm_mem.rendezvous(slot, group=self.group)))
        self.send_index = self.recv_index = 0
        current = torch.cuda.current_stream()
        self.send_stream.wait_stream(current)
        self.recv_stream.wait_stream(current)

    @nvtx_decorator("pp.rma.send")
    def send(self, tensor: torch.Tensor) -> None:
        if (
            tensor.shape != self.staging.shape
            or tensor.dtype != self.staging.dtype
            or tensor.device != self.staging.device
        ):
            raise ValueError("Symmetric P2P send tensor does not match the registered PP buffer")
        if not self.slot_limit and self.send_index >= len(self.slots):
            raise RuntimeError("Symmetric P2P send slot capacity exceeded")
        _, handle = self.slots[self.send_index % len(self.slots)]
        reuse = self.slot_limit and self.send_index >= len(self.slots)
        self.send_index += 1
        self.send_stream.wait_stream(torch.cuda.current_stream())
        # The schedule can replace tensor.data immediately. Detach to retain the original
        # storage and record the stream to prevent allocator reuse until the copy completes.
        source = tensor.detach()
        with torch.cuda.stream(self.send_stream):
            # Tag the block with send_stream while the detached alias still holds the
            # original storage. The allocator records its free-time event on this
            # stream only after the copy below was enqueued, so the event is ordered
            # past the copy regardless of where this call sits relative to it.
            source.record_stream(self.send_stream)
            nvtx_range_push("pp.rma.staging_copy")
            try:
                self.staging.copy_(source)
            finally:
                nvtx_range_pop("pp.rma.staging_copy")
            if reuse:
                self.symm_mem.wait_signal(self.reuse_handle, self.send_peer)
            nvtx_range_push("pp.rma.put_signal")
            try:
                self.symm_mem.put_signal(self.staging, handle, self.send_peer)
            finally:
                nvtx_range_pop("pp.rma.put_signal")

    @nvtx_decorator("pp.rma.recv_wait_signal")
    def recv(self):
        if not self.slot_limit and self.recv_index >= len(self.slots):
            raise RuntimeError("Symmetric P2P receive slot capacity exceeded")
        slot, handle = self.slots[self.recv_index % len(self.slots)]
        self.recv_index += 1
        with torch.cuda.stream(self.recv_stream):
            self.symm_mem.wait_signal(handle, self.recv_peer)
            if self.slot_limit:
                # Return ordinary storage: only the copy, not its backward consumer,
                # must finish before the remote sender can overwrite the registered slot.
                local = slot.clone()
                self.symm_mem.put_signal(self.reuse_source, self.reuse_handle, self.recv_peer)
                return local.requires_grad_(), _EventWork(self.recv_stream, local)
            ready = _EventWork(self.recv_stream)
        return slot.detach().requires_grad_(), ready

    def join(self, stream):
        stream.wait_stream(self.send_stream)
        stream.wait_stream(self.recv_stream)

    def finish_step(self, stream):
        """Acknowledge safe reuse of received slots once per step."""
        with torch.cuda.stream(self.recv_stream):
            self.recv_stream.wait_stream(stream)
            self.symm_mem.put_signal(self.ack_source, self.ack_handle, self.recv_peer)
        # Wait for the peer's acknowledgment of this step before the next send can reuse slots.
        with torch.cuda.stream(self.send_stream):
            if self.slot_limit:
                # Consume exactly the outstanding credits before resetting the indices.
                # The receive-stream credit puts are already ahead of the step fence.
                for _ in range(min(self.send_index, len(self.slots))):
                    self.symm_mem.wait_signal(self.reuse_handle, self.send_peer)
            self.symm_mem.wait_signal(self.ack_handle, self.send_peer)


class SymmetricP2PTransport:
    """Own registered buffers for both directions of a single PP group.

    Forward slots stay live until the step fence. Optionally, backward messages
    copy out of a bounded registered ring and credit each slot for early reuse.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        backward_group: dist.ProcessGroup,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        backward_slots: int = 0,
        reuse_group: dist.ProcessGroup | None = None,
    ):
        from torch.distributed import _symmetric_memory as symm_mem

        if not callable(getattr(symm_mem, "put_signal", None)) or not callable(
            getattr(symm_mem, "wait_signal", None)
        ):
            raise RuntimeError("Symmetric P2P requires PyTorch NCCL put_signal/wait_signal support")
        device = torch.device("cuda", torch.cuda.current_device())
        # get_backend can report the implicit CUDA default before any allocation.
        if symm_mem.get_backend(device) != "NCCL":
            symm_mem.set_backend("NCCL")
        rank, size = group.rank(), group.size()
        # Lazy PP groups have no NCCL communicator until their first collective.
        # Rendezvous in newer PyTorch registers windows on that communicator.
        dist.barrier(group=group, device_ids=[device.index])
        if backward_group is not group:
            dist.barrier(group=backward_group, device_ids=[device.index])
        if reuse_group is not None:
            dist.barrier(group=reuse_group, device_ids=[device.index])
        prev_peer, next_peer = (rank - 1) % size, (rank + 1) % size
        self.group = group
        self.backward_group = backward_group
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.forward = _Direction(symm_mem, group, shape, dtype, device, next_peer, prev_peer)
        self.backward = _Direction(
            symm_mem, backward_group, shape, dtype, device, prev_peer, next_peer,
            slot_limit=backward_slots, reuse_group=reuse_group,
        )

    def begin_step(self, capacity: int) -> None:
        """Allocate enough symmetric slots for all transfers in this step."""
        self.forward.begin_step(capacity)
        self.backward.begin_step(capacity)

    def communicate(
        self, *, send_next, send_prev, recv_prev: bool, recv_next: bool, wait_on_reqs: bool
    ) -> tuple:
        """Enqueue asynchronous sends and return work handles for pending receives."""
        reqs = {}
        input_tensor = output_grad = None
        if send_next is not None:
            self.forward.send(send_next)
        if send_prev is not None:
            self.backward.send(send_prev)
        if recv_prev:
            input_tensor, reqs["recv_prev"] = self.forward.recv()
        if recv_next:
            output_grad, reqs["recv_next"] = self.backward.recv()
        if wait_on_reqs:
            for req in reqs.values():
                req.wait()
            reqs = None
        return input_tensor, output_grad, reqs

    @nvtx_decorator("pp.rma.step_fence")
    def finish_step(self) -> None:
        """Fence receive-slot reuse with per-neighbor stream-ordered acknowledgments."""
        stream = torch.cuda.current_stream()
        # An acknowledgment can share the NCCL peer signal channel with payloads
        # in the opposite direction. Drain both directions before issuing either.
        self.forward.join(stream)
        self.backward.join(stream)
        self.forward.finish_step(stream)
        self.backward.finish_step(stream)
        # Join the acknowledgment waits before returning to the optimizer. This
        # preserves step-level safety without a collective across the whole PP group.
        self.forward.join(stream)
        self.backward.join(stream)
