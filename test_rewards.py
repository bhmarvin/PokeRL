"""Rewards stay what they were: three recorded battles, replayed.

    python -m pytest test_rewards.py

``tests_data/reward_battles.json.gz`` holds what the server sent each side of
three random battles, the actions taken, and the rewards the code gave before
terms that never paid were removed (played on a local server; the move and
item odds in it are estimates, since the real stats file isn't in the repo).
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np
import pytest
from poke_env.battle import Battle
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player import Player

import brent_agent.observation
from brent_agent import POKE_ENV_REWARD_KEYS, REWARD_CONFIG, BrentsRLAgent
from randbats_data import RandbatsMeta

HERE = Path(__file__).resolve().parent
DATA = json.loads(gzip.decompress((HERE / "tests_data" / "reward_battles.json.gz").read_bytes()))


@pytest.fixture
def agent(monkeypatch, tmp_path) -> BrentsRLAgent:
    """An agent that isn't connected to anything."""
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps(DATA["stats"]))
    monkeypatch.setattr(brent_agent.observation, "RandbatsMeta", lambda: RandbatsMeta(str(stats)))
    monkeypatch.setattr(SinglesEnv, "__init__", lambda self, *a, **k: setattr(self, "possible_agents", []))
    agent = BrentsRLAgent()
    agent._reward_buffer = WeakKeyDictionary()
    return agent


def read(battle: Battle, log: str) -> None:
    """What a poke-env player does with a message from the server."""
    for line in log.split("\n")[1:]:
        parts = line.split("|")
        if len(parts) < 2 or parts[1] in Player.MESSAGES_TO_IGNORE or parts[1] in ("init", "error"):
            continue
        if parts[1] == "request":
            if parts[2]:
                battle.parse_request(json.loads("|".join(parts[2:])))
        elif parts[1] == "win":
            battle.won_by(parts[2])
        elif parts[1] == "tie":
            battle.tied()
        else:
            battle.parse_message(parts)


@pytest.mark.parametrize("k", range(len(DATA["battles"])))
def test_recorded_rewards(agent, k):
    recorded = DATA["battles"][k]
    tag = next(e[2] for e in recorded["events"] if e[0] == "log").split("\n")[0].lstrip(">")
    battles = [Battle(tag, name, logging.getLogger("test"), gen=9) for name in recorded["names"]]
    rewards, expected = [], []
    for what, side, value in recorded["events"]:
        if what == "log":
            read(battles[side], value)
        elif what == "order":
            agent.action_to_order(np.int64(value), battles[side], strict=False)
        else:
            rewards.append(agent.calc_reward(battles[side]))
            expected.append(value)
    assert len(rewards) > 50 and battles[0].finished
    assert rewards == pytest.approx(expected, abs=1e-9)
    assert agent._tactical_shaping_counts == recorded["reasons"]


def test_every_weight_is_used_and_pays():
    source = (HERE / "brent_agent" / "agent.py").read_text()
    for key, weight in REWARD_CONFIG.items():
        if key not in POKE_ENV_REWARD_KEYS:
            assert weight != 0, f"{key} can never pay"
            assert re.search(rf'"{key}"', source), f"nothing uses {key}"
