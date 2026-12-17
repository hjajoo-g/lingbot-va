# Keyed, device-independent randomness for reproducible benchmark inputs.
#
# Every random draw that shapes a training sample comes from a CPU torch.Generator
# whose seed is derived from a string key, so the same (seed, step, position) produces
# bit-identical noise, timestep ids, coin flips and (chunk_size, window_size) on any device,
# world size, or after a resume. Tensors are generated on CPU and moved to the device after.
import hashlib

import torch

CHUNK_SIZE_RANGE = (1, 5)    # upstream torch.randint(1, 5): chunk_size in 1..4
WINDOW_SIZE_RANGE = (4, 65)  # upstream torch.randint(4, 65): window_size in 4..64


def key_to_seed(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def keyed_generator(*parts):
    g = torch.Generator(device="cpu")
    g.manual_seed(key_to_seed(*parts))
    return g


def train_sample_generator(seed, step, position):
    """Generator for the micro batch at global `position` of optimizer step `step`."""
    return keyed_generator("lbva", seed, step, position)


def _draw_chunk_window(g, force_window_size):
    chunk_size = int(torch.randint(*CHUNK_SIZE_RANGE, (1,), generator=g).item())
    window_size = int(torch.randint(*WINDOW_SIZE_RANGE, (1,), generator=g).item())
    if force_window_size is not None:
        window_size = int(force_window_size)
    return chunk_size, window_size


def det_v1_schedule(seed, step, force_window_size=None):
    """(chunk_size, window_size) for an optimizer step, shared by all micro batches of the step.

    Same marginal distribution as upstream (uniform chunk 1..4, window 4..64) but keyed by
    (seed, step); force_window_size optionally pins the window (e.g. 64 for reference anchors)."""
    return _draw_chunk_window(keyed_generator("lbva-sched", seed, step), force_window_size)


def sample_timestep_id_keyed(batch_size, generator, min_timestep_bd=0.0, max_timestep_bd=1.0,
                             num_train_timesteps=1000):
    """utils.sample_timestep_id with an explicit generator (same arithmetic)."""
    u = torch.rand(size=[batch_size], generator=generator)
    u = u * (max_timestep_bd - min_timestep_bd) + min_timestep_bd
    return (u * num_train_timesteps).clamp(min=0, max=num_train_timesteps - 1).to(torch.int64)


class StepSampler(torch.utils.data.Sampler):
    """Deterministic, resumable sample order for one rank.

    The global order is the concatenation of per-epoch permutations of range(n) keyed by
    (seed, epoch). Optimizer step s consumes global positions [s*G, (s+1)*G) with
    G = world_size * batch_size * grad_accum; position p goes to micro batch
    p // (world_size * batch_size) and rank (p // batch_size) % world_size. The order is
    therefore independent of the world size for a fixed G. `start` is a global cursor."""

    def __init__(self, n, seed, rank, world_size, batch_size=1, start=0, shuffle=True):
        self.n = n
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.start = start
        self.shuffle = shuffle
        self._perms = {}

    def global_index(self, pos):
        epoch, off = divmod(pos, self.n)
        if not self.shuffle:
            return off
        if epoch not in self._perms:
            self._perms = {epoch: torch.randperm(
                self.n, generator=keyed_generator("lbva-order", self.seed, epoch)).tolist()}
        return self._perms[epoch][off]

    def __iter__(self):
        span = self.world_size * self.batch_size
        base = (self.start // span) * span + self.rank * self.batch_size
        while True:
            for i in range(self.batch_size):
                yield self.global_index(base + i)
            base += span

    def __len__(self):
        return 2**62


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the det_v1 (chunk_size, window_size) table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--force-window-size", type=int, default=None)
    a = ap.parse_args()
    print("step,chunk_size,window_size")
    for s in range(a.steps):
        print(s, *det_v1_schedule(a.seed, s, a.force_window_size), sep=",")
