"""Prefetch and reuse small blocks of scene shards for perception training."""
from io import BytesIO

import numpy as np


def heldout(episodes):
    return (episodes.astype("int64") * 2654435761 % 4294967296) % 20 == 0


class SceneBatches:
    def __init__(self, root, rows, fields, rng, executor, *, evaluation=False, reuse=16, block_shards=4):
        self.root = root
        self.fields = fields
        self.rng = rng
        self.order = np.random.default_rng(rng.integers(2**32))
        self.executor = executor
        self.evaluation = evaluation
        self.reuse = reuse
        self.block_shards = block_shards
        self.rows = [row for row in rows
                     if np.any(heldout(np.arange(*row["seed_range"])) == evaluation)]
        if not self.rows:
            raise ValueError(f"No shards eligible for evaluation={evaluation}")
        self.files = self._files()
        self.block = self.pending = None
        self.used = reuse

    def _files(self):
        while True:
            for i in self.order.permutation(len(self.rows)):
                yield self.rows[i]["file"]

    def _load_block(self):
        shards, filenames = [], set()
        for _ in range(2 * len(self.rows)):
            if len(filenames) == len(self.rows):
                break
            filename = next(self.files)
            if filename in filenames:
                continue
            filenames.add(filename)
            with np.load(BytesIO((self.root / filename).read_bytes()), allow_pickle=False) as archive:
                eligible = heldout(archive["eps"]) == self.evaluation
                if eligible.any():
                    shards.append({field: archive[field][eligible] for field in self.fields})
            if len(shards) == self.block_shards:
                break
        if not shards:
            raise ValueError(f"No matching scene rows for evaluation={self.evaluation}")
        counts = np.array([len(next(iter(shard.values()))) for shard in shards])
        return shards, counts / counts.sum()

    def sample(self, size):
        if self.used == self.reuse:
            self.block = (self.pending or self.executor.submit(self._load_block)).result()
            self.pending = self.executor.submit(self._load_block)
            self.used = 0
        self.used += 1
        shards, weights = self.block
        shard = shards[self.rng.choice(len(shards), p=weights)]
        n = len(next(iter(shard.values())))
        indices = self.rng.choice(n, size=min(size, n), replace=False)
        return {field: value[indices] for field, value in shard.items()}
