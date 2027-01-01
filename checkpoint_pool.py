"""Checkpoint pool for PFSP-style self-play training.

Manages a directory of historical checkpoints and assigns them to
SubprocVecEnv workers via per-worker files. SelfPlayPlayer loads its file
again when a battle starts and the file has changed.

Results come back the other way. Each pool checkpoint carries its entry name
in its zip comment, so a worker always knows which opponent it is playing. It
appends one line per finished battle to a results file next to its checkpoint,
and collect_results() adds those lines to the pool's win rates.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import zipfile
from dataclasses import asdict, dataclass
from typing import BinaryIO, Optional, Union


def tag_checkpoint(path: str, name: str) -> None:
    """Store the pool entry name inside the checkpoint (as the zip comment)."""
    with zipfile.ZipFile(path, "a") as archive:
        archive.comment = name.encode("utf-8")


def read_checkpoint_tag(source: Union[str, BinaryIO]) -> Optional[str]:
    """Return the pool entry name stored in a checkpoint, or None."""
    with zipfile.ZipFile(source) as archive:
        return archive.comment.decode("utf-8") or None


def results_path(worker_path: str) -> str:
    """File where the worker that watches worker_path reports its battles."""
    return worker_path + ".results.jsonl"


def append_result(worker_path: str, opponent: str, agent_won: Optional[bool]) -> None:
    """Report one finished battle (agent_won is None for a tie)."""
    line = json.dumps({"opponent": opponent, "agent_won": agent_won})
    with open(results_path(worker_path), "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


@dataclass
class PoolEntry:
    name: str
    path: str  # path inside pool directory
    wins: int = 0
    losses: int = 0
    games: int = 0

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games > 0 else 0.5


class CheckpointPool:
    """Manages a pool of historical checkpoints for league-style self-play.

    Workers each watch a unique file (opponent_0.zip, opponent_1.zip, etc.).
    The pool periodically reassigns which checkpoint each worker's file
    points to, using PFSP sampling to prioritize hard opponents.
    """

    def __init__(self, pool_dir: str, max_size: int = 8):
        self.pool_dir = pool_dir
        self.max_size = max_size
        self.entries: list[PoolEntry] = []
        self._generation = 0
        self._result_offsets: dict[str, int] = {}  # bytes already counted per results file
        os.makedirs(pool_dir, exist_ok=True)
        self._load_manifest()

    def _manifest_path(self) -> str:
        return os.path.join(self.pool_dir, "manifest.json")

    def _load_manifest(self) -> None:
        path = self._manifest_path()
        if not os.path.exists(path):
            return
        with open(path) as f:
            data = json.load(f)
        self._generation = data.get("generation", 0)
        self._result_offsets = data.get("result_offsets", {})
        self.entries = [PoolEntry(**e) for e in data.get("entries", [])]
        # Pools saved before checkpoints were tagged.
        for entry in self.entries:
            if os.path.exists(entry.path) and read_checkpoint_tag(entry.path) != entry.name:
                tag_checkpoint(entry.path, entry.name)

    def save_manifest(self) -> None:
        data = {
            "generation": self._generation,
            "result_offsets": self._result_offsets,
            "entries": [asdict(e) for e in self.entries],
        }
        path = self._manifest_path()
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def add(self, checkpoint_path: str, name: Optional[str] = None) -> str:
        """Copy checkpoint into pool. Returns pool path. Evicts oldest if full."""
        if name is None:
            name = f"gen_{self._generation}"
        self._generation += 1

        pool_path = os.path.join(self.pool_dir, f"{name}.zip")
        shutil.copy2(checkpoint_path, pool_path)
        tag_checkpoint(pool_path, name)

        self.entries.append(PoolEntry(name=name, path=pool_path))

        # Evict oldest if over capacity (keep newest)
        while len(self.entries) > self.max_size:
            evicted = self.entries.pop(0)
            if os.path.exists(evicted.path):
                os.remove(evicted.path)
            print(f"  [Pool] evicted {evicted.name} (WR={evicted.win_rate:.0%})", flush=True)

        self.save_manifest()
        print(
            f"  [Pool] added {name} (pool size={len(self.entries)})",
            flush=True,
        )
        return pool_path

    def update_result(self, pool_name: str, won: Optional[bool]) -> None:
        """Record one battle against a pool checkpoint (won is None for a tie).

        Results for checkpoints that were evicted meanwhile are ignored.
        """
        for entry in self.entries:
            if entry.name == pool_name:
                entry.games += 1
                if won is True:
                    entry.wins += 1
                elif won is False:
                    entry.losses += 1
                return

    def collect_results(self, worker_paths: list[str]) -> int:
        """Add the battles that workers reported since the last call.

        Returns the number of new results read. Each results file is only
        ever appended to. The pool remembers how far it has read, so no
        battle counts twice, even after a restart.
        """
        collected = 0
        for worker_path in worker_paths:
            path = results_path(worker_path)
            if not os.path.exists(path):
                continue
            key = os.path.basename(path)
            offset = self._result_offsets.get(key, 0)
            if os.path.getsize(path) < offset:
                offset = 0  # the file was replaced
            with open(path, "rb") as f:
                f.seek(offset)
                data = f.read()
            # Leave a line that is still being written for the next call.
            data = data[: data.rfind(b"\n") + 1]
            self._result_offsets[key] = offset + len(data)
            for line in data.splitlines():
                try:
                    result = json.loads(line)
                except ValueError:
                    continue  # a worker was killed while writing this line
                self.update_result(result["opponent"], result["agent_won"])
                collected += 1

        self.save_manifest()
        return collected

    def sample_pfsp(self, n: int) -> list[PoolEntry]:
        """Sample n entries weighted by difficulty (PFSP).

        Prioritizes opponents the agent struggles against:
        weight ∝ (1 - win_rate)^2
        Unexplored entries (< 5 games) get weight 1.0.
        """
        if not self.entries:
            return []

        weights = []
        for entry in self.entries:
            if entry.games < 5:
                w = 1.0  # explore unknown opponents
            else:
                w = max((1.0 - entry.win_rate) ** 2, 0.01)  # floor to avoid zero
            weights.append(w)

        return random.choices(self.entries, weights=weights, k=n)

    def assign_to_workers(self, worker_paths: list[str]) -> list[str]:
        """Sample from pool and copy to each worker's watched file.

        Returns list of pool entry names assigned to each worker.
        """
        if not self.entries:
            return []

        sampled = self.sample_pfsp(len(worker_paths))
        assignments = []

        for worker_path, entry in zip(worker_paths, sampled):
            shutil.copy2(entry.path, worker_path)
            assignments.append(entry.name)

        return assignments

    def setup_worker_paths(self, n_workers: int) -> list[str]:
        """Create per-worker checkpoint file paths."""
        paths = []
        for i in range(n_workers):
            path = os.path.join(self.pool_dir, f"opponent_{i}.zip")
            paths.append(path)
        return paths

    def seed(self, checkpoint_path: str, name: str = "seed") -> None:
        """Seed the pool with an initial checkpoint if empty."""
        if self.entries:
            return
        self.add(checkpoint_path, name=name)

    def summary(self) -> str:
        """Human-readable pool status."""
        lines = [f"Pool ({len(self.entries)}/{self.max_size}):"]
        for e in self.entries:
            wr = f"{e.win_rate:.0%}" if e.games >= 5 else "?"
            lines.append(f"  {e.name}: WR={wr} ({e.wins}W/{e.losses}L, {e.games}G)")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.entries)
