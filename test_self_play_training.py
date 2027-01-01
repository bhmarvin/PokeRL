"""Tests for the learning rate schedule and the self-play checkpoint pool.

No Showdown server and no randbats data file needed:

    python -m pytest test_self_play_training.py
"""
from __future__ import annotations

import argparse
import os
import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

import checkpoint_pool
import self_play
import train_ppo
from brent_agent import VECTOR_LENGTH
from checkpoint_pool import CheckpointPool, append_result, read_checkpoint_tag, results_path
from self_play import SelfPlayPlayer

N_ACTIONS = 26


class TinyEnv(gym.Env):
    """PokeRL's observation and action spaces with two-step episodes."""

    observation_space = gym.spaces.Dict({
        "observation": gym.spaces.Box(-np.inf, np.inf, (VECTOR_LENGTH,), np.float32),
        "action_mask": gym.spaces.Box(0, 1, (N_ACTIONS,), np.int64),
    })
    action_space = gym.spaces.Discrete(N_ACTIONS)

    def _obs(self):
        return {
            "observation": np.zeros(VECTOR_LENGTH, np.float32),
            "action_mask": np.ones(N_ACTIONS, np.int64),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        return self._obs(), 0.0, self.t >= 2, False, {}


def train_args(tmp_path, **overrides):
    values = dict(
        output_dir=str(tmp_path), learning_rate=3e-4, ent_coef=0.01, device="cpu",
        seed=0, resume_from=None, use_lstm=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class RecordLearningRate(BaseCallback):
    """Collects the optimizer's learning rate after each update."""

    def __init__(self):
        super().__init__()
        self.rates = []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps:
            self.rates.append(self.model.policy.optimizer.param_groups[0]["lr"])

    def _on_training_end(self):
        self.rates.append(self.model.policy.optimizer.param_groups[0]["lr"])


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """One small real PPO checkpoint, reused by the tests that load weights."""
    path = tmp_path_factory.mktemp("ckpt") / "model.zip"
    model = train_ppo.build_model(train_args(path.parent), Monitor(TinyEnv()))
    model.save(str(path))
    return str(path)


# --- learning rate ---------------------------------------------------------

def test_linear_anneal_falls_to_ten_percent():
    schedule = train_ppo.linear_anneal(3e-4)
    assert schedule(1.0) == pytest.approx(3e-4)   # start of training
    assert schedule(0.5) == pytest.approx(1.65e-4)
    assert schedule(0.0) == pytest.approx(3e-5)   # end of training


def test_fresh_run_lowers_the_optimizer_learning_rate(tmp_path):
    model = train_ppo.build_model(train_args(tmp_path), Monitor(TinyEnv()))
    model.n_epochs = 1
    model.tensorboard_log = None  # tensorboard is optional
    recorder = RecordLearningRate()
    model.learn(3 * model.n_steps, callback=recorder)
    # SB3 updates progress after each rollout, so updates see 2/3, 1/3 and 0.
    assert recorder.rates == pytest.approx([2.1e-4, 1.2e-4, 3e-5])


def test_resumed_run_keeps_its_stage_learning_rate(tmp_path, checkpoint):
    args = train_args(tmp_path, resume_from=checkpoint, learning_rate=5e-5)
    model = train_ppo.build_model(args, Monitor(TinyEnv()))
    assert model.lr_schedule(1.0) == model.lr_schedule(0.0) == pytest.approx(5e-5)


# --- pool ------------------------------------------------------------------

def make_pool(tmp_path, checkpoint, names, n_workers=1):
    pool = CheckpointPool(str(tmp_path / "pool"))
    for i, name in enumerate(names):
        # Distinct ages, oldest first, like checkpoints from a real run.
        pool.add(checkpoint, name=name)
        os.utime(pool.entries[-1].path, (1_000_000 + i, 1_000_000 + i))
    return pool, pool.setup_worker_paths(n_workers)


def assign(pool, monkeypatch, worker, name):
    entry = next(e for e in pool.entries if e.name == name)
    with monkeypatch.context() as m:
        m.setattr(pool, "sample_pfsp", lambda n: [entry] * n)
        pool.assign_to_workers([worker])


def entry(pool, name):
    return next(e for e in pool.entries if e.name == name)


def test_pool_checkpoints_carry_their_name_and_still_load(tmp_path, checkpoint):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["old"])
    pool.assign_to_workers([worker])
    assert read_checkpoint_tag(worker) == "old"
    assert read_checkpoint_tag(checkpoint) is None
    PPO.load(worker, device="cpu")


def test_untagged_pools_from_earlier_runs_get_tagged(tmp_path, checkpoint, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(checkpoint_pool, "tag_checkpoint", lambda path, name: None)
        pool, _ = make_pool(tmp_path, checkpoint, ["old"])
    assert read_checkpoint_tag(pool.entries[0].path) is None
    reopened = CheckpointPool(pool.pool_dir)
    assert read_checkpoint_tag(reopened.entries[0].path) == "old"


def test_collect_results_counts_each_battle_once(tmp_path, checkpoint):
    pool, workers = make_pool(tmp_path, checkpoint, ["a", "b"], n_workers=2)
    append_result(workers[0], "a", True)
    append_result(workers[0], "a", False)
    append_result(workers[1], "b", None)
    append_result(workers[1], "evicted", True)
    assert pool.collect_results(workers) == 4
    assert pool.collect_results(workers) == 0

    # A restart must not count them again, and must keep what was counted.
    pool = CheckpointPool(pool.pool_dir)
    assert pool.collect_results(workers) == 0
    assert (entry(pool, "a").wins, entry(pool, "a").losses, entry(pool, "a").games) == (1, 1, 2)
    assert (entry(pool, "b").wins, entry(pool, "b").losses, entry(pool, "b").games) == (0, 0, 1)


def test_collect_results_waits_for_a_whole_line(tmp_path, checkpoint):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["a"])
    with open(results_path(worker), "a") as f:
        f.write('{"opponent": "a", ')
    assert pool.collect_results([worker]) == 0
    with open(results_path(worker), "a") as f:
        f.write('"agent_won": true}\n')
    assert pool.collect_results([worker]) == 1
    assert entry(pool, "a").wins == 1


def test_reported_results_make_hard_opponents_more_likely(tmp_path, checkpoint):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["easy", "hard"])
    for i in range(10):
        append_result(worker, "easy", i < 9)   # 90% win rate, weight 0.01
        append_result(worker, "hard", i < 2)   # 20% win rate, weight 0.64
    pool.collect_results([worker])
    random.seed(0)
    picks = [e.name for e in pool.sample_pfsp(1000)]
    assert picks.count("hard") > 950


# --- self-play opponent ----------------------------------------------------

@pytest.fixture
def no_data_file(monkeypatch):
    """The observation builder needs a data file that isn't in the repo."""
    builder = lambda: SimpleNamespace(embed_battle=lambda battle: np.zeros(VECTOR_LENGTH, np.float32))
    monkeypatch.setattr(self_play, "BrentObservationVectorBuilder", builder)
    monkeypatch.setattr(SelfPlayPlayer, "_build_action_mask",
                        lambda self, battle: np.ones(N_ACTIONS, np.int64))
    monkeypatch.setattr(self_play.SinglesEnv, "action_to_order",
                        staticmethod(lambda *args, **kwargs: "order"))


def battle(tag, *, finished=False, won=None):
    """A battle as the opponent sees it."""
    return SimpleNamespace(battle_tag=tag, finished=finished, won=won)


def finish(b, won):
    b.finished, b.won = True, won


def test_opponent_switches_to_older_checkpoints(tmp_path, checkpoint, monkeypatch, no_data_file):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["old", "new"])
    assign(pool, monkeypatch, worker, "new")
    player = SelfPlayPlayer(worker)
    assert player.opponent_name == "new"

    assign(pool, monkeypatch, worker, "old")
    player.choose_move(battle("b1"))
    assert player.opponent_name == "old"


def test_results_go_to_the_opponent_that_played(tmp_path, checkpoint, monkeypatch, no_data_file):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["old", "new"])
    assign(pool, monkeypatch, worker, "new")
    player = SelfPlayPlayer(worker)

    first = battle("b1")
    player.choose_move(first)
    assign(pool, monkeypatch, worker, "old")      # reassigned in the middle of b1
    player.choose_move(first)
    assert player.opponent_name == "new"          # b1 is finished by who started it

    finish(first, won=False)                      # the opponent lost, so the agent won
    second = battle("b2")
    player.choose_move(second)
    assert player.opponent_name == "old"
    finish(second, won=True)                      # the opponent won, so the agent lost
    player.choose_move(battle("b3"))

    assert pool.collect_results([worker]) == 2
    assert (entry(pool, "new").wins, entry(pool, "new").losses) == (1, 0)
    assert (entry(pool, "old").wins, entry(pool, "old").losses) == (0, 1)


def test_half_written_checkpoint_is_retried(tmp_path, checkpoint, monkeypatch, no_data_file):
    pool, [worker] = make_pool(tmp_path, checkpoint, ["old", "new"])
    assign(pool, monkeypatch, worker, "old")
    player = SelfPlayPlayer(worker)
    model = player.model

    with open(entry(pool, "new").path, "rb") as f:
        data = f.read()
    with open(worker, "wb") as f:
        f.write(data[: len(data) // 2])
    player.choose_move(battle("b1"))
    assert player.opponent_name == "old" and player.model is model

    assign(pool, monkeypatch, worker, "new")
    player.choose_move(battle("b2"))
    assert player.opponent_name == "new"


def test_plain_checkpoint_reports_nothing(tmp_path, checkpoint, no_data_file):
    player = SelfPlayPlayer(checkpoint)
    player.choose_move(battle("b1", finished=True, won=True))
    player.choose_move(battle("b2"))
    assert not os.path.exists(results_path(checkpoint))


# --- eval callback ---------------------------------------------------------

def test_eval_counts_results_before_it_reassigns(tmp_path, checkpoint, monkeypatch):
    """The callback is where the pool was never told about results."""
    pool, [worker] = make_pool(tmp_path, checkpoint, ["a"])
    append_result(worker, "a", True)


    inner = TinyEnv()
    inner.battle1 = SimpleNamespace(won=True, lost=False)
    inner.get_decision_audit_report = dict
    inner.get_tactical_shaping_report = dict
    outer = TinyEnv()
    outer.env = inner
    monkeypatch.setattr(train_ppo, "create_wrapped_env", lambda *args: Monitor(outer))

    callback = train_ppo.PokeEnvEvalCallback(
        args=argparse.Namespace(eval_opponent="random"), eval_freq=1, n_eval_episodes=1,
        best_model_save_path=str(tmp_path / "best"), log_path=str(tmp_path),
        pool=pool, worker_checkpoint_paths=[worker], verbose=0,
    )
    callback.model = PPO.load(checkpoint, device="cpu")
    callback.n_calls = 1
    callback._on_step()

    assert entry(pool, "a").wins == 1
    assert len(pool) == 2                         # the new best model joined
    assert os.path.exists(worker)                 # and the worker got an opponent
