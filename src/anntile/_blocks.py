"""Read scheduled blocks into reusable buffers under one dataset lease.

anntile: tiled storage of AnnData counts
Copyright (C) 2026 Ning Wang

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import warnings

import numpy as np
import torch

OUTPUTS = ('tuple', 'dict', 'joined')
DEFAULT_PREFETCH = 2  # Batches made ahead, as DataLoader's prefetch_factor (per thread in cpu and backed modes)


class BlockReader:
    """Own a dataset lease and its producer until the reader closes."""

    def __init__(self, dataset, read_size, output, prefetch_factor=DEFAULT_PREFETCH, *, lazy=False):
        self._dataset = dataset
        self._read_size = read_size
        self.output = output
        self.prefetch_factor = prefetch_factor
        self.producer = self._ring = self._host_views = self._device_batch = None
        # Only one reader may use the dataset at a time. Indexed reads can defer ring
        # allocation until a schedule actually requests complete blocks.
        dataset._acquire()
        try:
            if read_size and not lazy:
                self._allocate_ring()
        except BaseException:
            self.close()
            raise

    # Release the dataset only after the producer stops writing into our slots.
    def close(self):
        try:
            self.stop()
        finally:
            self._ring = self._host_views = self._device_batch = None
            self._dataset._release()

    # End one schedule but keep the lease and ring for the next epoch.
    def stop(self):
        if self.producer is not None:
            producer, self.producer = self.producer, None
            producer.close()

    def _allocate_ring(self):
        from anntile._cpu_producer import DeviceRing, HostRing

        dataset = self._dataset
        covariates = dataset._covariates
        # Each slot holds a whole read of float32 rows. Counts and covariates share
        # one allocation so they stay aligned through copies and batch assembly.
        width = dataset.n_genes + (0 if covariates is None else covariates.shape[1])
        if dataset.mode == 'gpu':
            # GPU decoding writes directly into device slots. Reserve a slot for the
            # consumer plus the prefetched reads. Synchronous Python needs only one.
            n_slots = 1 if dataset.backend == 'python' else self.prefetch_factor + 1
            warn_if_gpu_short(n_slots * self._read_size * width * 4, dataset.device)
            self._ring = DeviceRing(n_slots, self._read_size, width, dataset.device, staged=False)
            return
        # Native producers need at least two more slots than threads.
        n_slots = 1 if dataset.backend == 'python' else max(dataset.threads + 2, self.prefetch_factor * dataset.threads + 1)
        # Host decoding with native CUDA delivery stages each slot in pinned memory.
        # The Python fallback below copies a host view into one reusable device tensor.
        if dataset.device.type == 'cuda' and dataset.backend != 'python':
            self._ring = DeviceRing(n_slots, self._read_size, width, dataset.device)
            return
        self._ring = HostRing(n_slots, self._read_size, width)
        # Producers return the same NumPy slot objects repeatedly. Cache one tensor
        # view per slot to avoid wrapping its storage again for every batch.
        self._host_views = {id(slot): torch.from_numpy(slot) for slot in self._ring.slots}
        if dataset.device.type == 'cuda':
            self._device_batch = torch.empty((self._read_size, width), dtype=torch.float32, device=dataset.device)

    def start(self, block_ids):
        """Start the producer for this schedule and retain it for cleanup."""
        dataset = self._dataset
        # Each row of block_ids is one fixed-width read. The producer follows that
        # schedule, leaving shuffling and partial-row handling to the loader.
        if self._ring is None:
            self._allocate_ring()
        if dataset.mode == 'gpu':
            self.producer = dataset._source.start_epoch(block_ids, self._ring)
        elif dataset.backend == 'python':
            from anntile._python_producer import PythonProducer

            self.producer = PythonProducer(dataset._matrices, dataset.n_genes, block_ids, self._ring.slots[0],
                                           cell_block=dataset.cell_block, columns=dataset._columns,
                                           covariates=dataset._covariates)
        else:
            from anntile._cpu_producer import CpuProducer

            self.producer = CpuProducer(dataset._stores, dataset.n_genes, block_ids, self._ring,
                                        covariates=dataset._covariates, threads=dataset.threads)
        return self.producer

    def joined(self, batch):
        """Return joined counts and covariates as a tensor on the output device."""
        if isinstance(batch, np.ndarray):
            batch = self._host_views[id(batch)]
            if self._device_batch is not None:
                # The python backend's host batch, copied to the device (synchronously: the buffer is reused)
                batch = self._device_batch.copy_(batch)
        return batch

    def batch(self, batch):
        # Split columns only after the caller has assembled the final rows. Both
        # slices borrow the joined tensor's storage, regardless of the return layout.
        batch = self.joined(batch)
        if self.output == 'joined':
            return batch
        dataset = self._dataset
        counts = batch[:, :dataset.n_genes]
        covariates = batch[:, dataset.n_genes:] if dataset._covariates is not None else None
        return (counts, covariates) if self.output == 'tuple' else dict(counts=counts, covariates=covariates)

def warn_if_gpu_short(n_bytes, device):
    """Warn if mode='gpu' looks bigger than the device's free memory, naming mode='cpu'."""
    free, _ = torch.cuda.mem_get_info(device)
    if n_bytes > free:
        warnings.warn(f"the GPU tiles (about {n_bytes / 1e9:.1f} GB) look bigger than the free GPU memory "
                      f"({free / 1e9:.1f} GB): mode='cpu' holds them in host RAM instead", stacklevel=4)
