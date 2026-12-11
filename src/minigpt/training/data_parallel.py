"""Training on several GPUs at once (data parallel).

Every GPU keeps its own copy of the model and computes the forward and the
backward pass for its part of the batch. The main GPU (number 0) then
collects the gradients, averages them and makes the optimizer step alone;
afterwards it copies the new weights to the other GPUs. The result is the
same step that one GPU would make for the whole batch.

The GPUs work at the same time because CuPy only queues kernels: Python
gives GPU 0 its work and moves on to GPU 1 without waiting. Data moves
between the cards through CUDA events instead of host synchronization, so
the CPU never waits for a GPU in the middle of a step.

With NumPy (no GPU) the "devices" are only copies of the model in RAM. That
mode is meant for tests: it checks the arithmetic without CUDA.
"""

from contextlib import nullcontext
from itertools import pairwise

import numpy as np

from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.xp import get_xp, is_gpu
from minigpt.models.gpt import GPT


def _to_host(array):
    """Batches are split on the CPU; GPU arrays are copied back once."""
    if array is None:
        return None
    if hasattr(array, "get"):
        return array.get()
    return np.asarray(array)


def _shard_rows(batch_size, num_devices):
    """Row ranges of the batch for each device; the last ones may be empty."""
    bounds = np.linspace(0, batch_size, num_devices + 1).round().astype(int)
    return [slice(int(a), int(b)) for a, b in pairwise(bounds)]


class DataParallel:
    def __init__(self, model: GPT, num_devices: int):
        if isinstance(num_devices, bool) or not isinstance(num_devices, int):
            raise TypeError("num_devices must be an int")
        if num_devices < 2:
            raise ValueError("DataParallel needs at least 2 devices")
        if not isinstance(model, GPT):
            raise TypeError("DataParallel supports only GPT models")

        self.num_devices = num_devices
        self.gpu = is_gpu()
        if self.gpu:
            cupy = get_xp()
            available = cupy.cuda.runtime.getDeviceCount()
            if available < num_devices:
                raise RuntimeError(
                    f"Requested {num_devices} GPUs, but only {available} are visible"
                )
            self._cupy = cupy
            self._enable_peer_access()

        self.replicas = [model]
        for device in range(1, num_devices):
            with self.device(device):
                replica = GPT(
                    vocab_size=model.vocab_size,
                    context_length=model.context_length,
                    embedding_dim=model.embedding_dim,
                    num_heads=model.num_heads,
                    num_layers=model.num_layers,
                    expansion_factor=model.expansion_factor,
                    dropout=model.dropout,
                    tie_embeddings=model.tie_embeddings,
                    positional=model.positional,
                    norm=model.norm_type,
                    feed_forward=model.feed_forward,
                )
                replica.set_neftune(model.neftune_alpha)
            self.replicas.append(replica)

        self.parameters = [replica.parameters() for replica in self.replicas]
        sizes = {len(parameters) for parameters in self.parameters}
        if len(sizes) != 1:
            raise RuntimeError("Model replicas have different parameter lists")

        # Buffers on GPU 0 that receive the gradients of the other GPUs.
        xp = get_xp()
        with self.device(0):
            self._received = [
                [xp.empty_like(p.data) for p in self.parameters[0]]
                for _ in range(1, num_devices)
            ]
            self._received_metrics = [
                xp.empty(2, dtype=xp.float32) for _ in range(1, num_devices)
            ]
        # Per device: (weighted loss, correct) summed over the micro-batches
        # of one optimizer step, and the event after its last backward.
        # Kept until the next step: GPU 0 may still be copying from them.
        self._metric_sums = [None] * num_devices
        self._finished = [None] * num_devices

        self.broadcast_parameters()

    @property
    def model(self):
        return self.replicas[0]

    # ------------------------------------------------------------------
    # Device helpers. On NumPy they do nothing, which keeps one code path.
    # ------------------------------------------------------------------
    def device(self, index):
        if self.gpu:
            return self._cupy.cuda.Device(index)
        return nullcontext()

    def _stream(self):
        return self._cupy.cuda.get_current_stream() if self.gpu else None

    def _record_event(self):
        """Mark the end of the work queued so far on the current GPU."""
        if not self.gpu:
            return None
        event = self._cupy.cuda.Event(disable_timing=True)
        event.record(self._stream())
        return event

    def _wait_for(self, event):
        """Make the current GPU wait (on the GPU, not on the CPU) for event."""
        if event is not None:
            self._stream().wait_event(event)

    def _copy(self, destination, source):
        """Copy between devices; queued on the current GPU's stream."""
        if not self.gpu:
            destination[...] = source
            return
        if not (
            destination.flags.c_contiguous and source.flags.c_contiguous
        ):
            raise RuntimeError("Only contiguous arrays can be copied between GPUs")
        if destination.nbytes != source.nbytes:
            raise RuntimeError("Copy between arrays of different sizes")
        destination.data.copy_from_device_async(
            source.data, source.nbytes, self._stream()
        )

    def _enable_peer_access(self):
        """Direct GPU-to-GPU copies; without them CUDA goes through RAM."""
        runtime = self._cupy.cuda.runtime
        for device in range(self.num_devices):
            for peer in range(self.num_devices):
                if device == peer:
                    continue
                try:
                    if not runtime.deviceCanAccessPeer(device, peer):
                        continue
                    with self.device(device):
                        runtime.deviceEnablePeerAccess(peer)
                except runtime.CUDARuntimeError:
                    # Already enabled, or not supported: copies still work.
                    pass

    def synchronize(self):
        """Wait until every GPU is done; for timing and profiling only."""
        if not self.gpu:
            return
        for device in range(self.num_devices):
            with self.device(device):
                self._stream().synchronize()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def broadcast_parameters(self):
        """Copy the weights of GPU 0 to the other replicas."""
        with self.device(0):
            for replica_parameters in self.parameters[1:]:
                for source, destination in zip(
                    self.parameters[0], replica_parameters
                ):
                    self._copy(destination.data, source.data)
            ready = self._record_event()
        for device in range(1, self.num_devices):
            with self.device(device):
                # Everything the GPU does from now on sees the new weights.
                self._wait_for(ready)

    def _split(self, inputs, targets, mask):
        shards = []
        for device, rows in enumerate(
            _shard_rows(len(inputs), self.num_devices)
        ):
            shard_inputs = inputs[rows]
            shard_targets = targets[rows]
            shard_mask = None if mask is None else mask[rows]
            if shard_mask is None:
                tokens = shard_targets.size
            else:
                tokens = float(shard_mask.astype(np.float32).sum())
                if tokens > 0:
                    # Columns after the last trained token cannot change
                    # the loss (attention is causal), so they are not sent.
                    used = np.flatnonzero(shard_mask.any(axis=0))[-1] + 1
                    shard_inputs = shard_inputs[:, :used]
                    shard_targets = shard_targets[:, :used]
                    shard_mask = shard_mask[:, :used]
            if tokens > 0:
                shards.append(
                    (device, shard_inputs, shard_targets, shard_mask, tokens)
                )
        return shards

    def zero_grad(self):
        """Start a new optimizer step on the other GPUs.

        The gradients of GPU 0 are zeroed by the optimizer, as without
        DataParallel.
        """
        for device in range(1, self.num_devices):
            with self.device(device):
                for parameter in self.parameters[device]:
                    parameter.zero_grad()
        self._metric_sums = [None] * self.num_devices
        self._finished = [None] * self.num_devices

    @staticmethod
    def count_tokens(targets, target_mask=None):
        """Trained tokens of a batch, counted on the CPU."""
        if target_mask is None:
            return int(np.asarray(_to_host(targets)).size)
        return float(_to_host(target_mask).astype(np.float32).sum())

    def forward_backward(
        self,
        inputs,
        targets,
        target_mask=None,
        validate=False,
        *,
        grad_weight=1.0,
        loss_scale=1.0,
        accumulate=False,
    ):
        """Compute gradients of the whole batch into the parameters of GPU 0.

        Returns (loss, correct, count) like GPTTrainer.train_step with
        defer_metrics=True: loss and correct stay on GPU 0, count is a number.
        The caller zeroes the gradients of GPU 0 before and makes the
        optimizer step after; then it calls broadcast_parameters().

        Gradient accumulation: the caller calls zero_grad(), then this method
        with accumulate=True for every micro-batch, with grad_weight = its
        share of the step's tokens, and finally reduce(). Each GPU keeps
        adding into its own gradients, so the cards exchange them once per
        optimizer step, not once per micro-batch. loss_scale multiplies the
        gradients (mixed precision); the returned loss is not scaled.
        """
        inputs = _to_host(inputs)
        targets = _to_host(targets)
        mask = _to_host(target_mask)
        if len(inputs) != len(targets) or (
            mask is not None and mask.shape != targets.shape
        ):
            raise ValueError("Inputs, targets and mask must have matching rows")

        shards = self._split(inputs, targets, mask)
        if not shards:
            raise ValueError("Batch contains no active tokens")
        if not accumulate:
            self.zero_grad()
        total_tokens = sum(shard[-1] for shard in shards)
        xp = get_xp()

        # Upload first: copying from RAM waits for the GPU, so it must not
        # stand between the kernels of two GPUs.
        uploaded = []
        for device, shard_inputs, shard_targets, shard_mask, tokens in shards:
            with self.device(device):
                uploaded.append((
                    device,
                    xp.asarray(shard_inputs),
                    xp.asarray(shard_targets),
                    None if shard_mask is None else xp.asarray(
                        shard_mask, dtype=xp.float32
                    ),
                    tokens,
                ))

        for device, shard_inputs, shard_targets, shard_mask, tokens in uploaded:
            with self.device(device):
                replica = self.replicas[device]
                replica.set_training(True)
                logits = replica(shard_inputs)
                loss = sparse_cross_entropy(
                    logits,
                    shard_targets,
                    mask=shard_mask,
                    validate=validate,
                    # Checked on the CPU in _split; on the GPU it would wait.
                    check_mask_sum=False,
                )
                # This shard's share of the whole step: the gradients of all
                # devices and micro-batches simply add up.
                weight = grad_weight * tokens / total_tokens
                loss.backward(weight * loss_scale)

                predictions = logits.data.argmax(axis=-1)
                hits = predictions == shard_targets
                if shard_mask is None:
                    correct = hits.sum()
                else:
                    correct = (hits * shard_mask).sum()
                metrics = xp.stack([
                    loss.data.astype(xp.float32) * weight,
                    correct.astype(xp.float32),
                ])
                previous = self._metric_sums[device]
                self._metric_sums[device] = (
                    metrics if previous is None else previous + metrics
                )
                self._finished[device] = self._record_event()

        count = total_tokens if mask is not None else int(total_tokens)
        if accumulate:
            return count
        loss_value, correct_value = self.reduce()
        return loss_value, correct_value, count

    def reduce(self):
        """Add the gradients of the other GPUs to GPU 0.

        Returns (loss, correct) of the step on GPU 0; the loss is the token
        weighted mean when the grad_weights of the micro-batches sum to 1.
        """
        xp = get_xp()
        with self.device(0):
            loss_value = xp.zeros((), dtype=xp.float32)
            correct_value = xp.zeros((), dtype=xp.float32)
            if self._metric_sums[0] is not None:
                loss_value += self._metric_sums[0][0]
                correct_value += self._metric_sums[0][1]

            for device in range(1, self.num_devices):
                if self._metric_sums[device] is None:
                    continue
                self._wait_for(self._finished[device])
                received = self._received[device - 1]
                for buffer, parameter in zip(received, self.parameters[device]):
                    self._copy(buffer, parameter.grad)
                received_metrics = self._received_metrics[device - 1]
                self._copy(received_metrics, self._metric_sums[device])

                for buffer, parameter in zip(received, self.parameters[0]):
                    parameter.grad += buffer
                loss_value += received_metrics[0]
                correct_value += received_metrics[1]

        return loss_value, correct_value
