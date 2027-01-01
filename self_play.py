"""Self-play opponent: wraps a PPO checkpoint as a poke_env Player.

Between battles it loads its checkpoint file again if the file has changed,
so the opponent evolves during training. When the checkpoint came from a
CheckpointPool, it also reports each finished battle back to the pool.
"""
from __future__ import annotations

import io
import os
import random
from typing import Optional

import numpy as np
from stable_baselines3 import PPO

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder, DefaultBattleOrder
from poke_env.ps_client import AccountConfiguration

from brent_agent import VECTOR_LENGTH, BrentObservationVectorBuilder
from brent_agent.agent import BrentsRLAgent
from checkpoint_pool import append_result, read_checkpoint_tag


class SelfPlayPlayer(Player):
    """A poke_env Player that chooses moves via a PPO checkpoint.

    The checkpoint file is checked at the start of each battle, never in the
    middle of one, so a battle is played by one opponent from start to finish
    and its result belongs to that opponent.
    """

    def __init__(
        self,
        checkpoint_path: str,
        *,
        device: str = "cpu",
        battle_format: str = "gen9randombattle",
        log_level: int = 40,
        start_listening: bool = False,
    ):
        uid = f"{os.getpid()}{random.randint(1000, 9999)}"
        super().__init__(
            account_configuration=AccountConfiguration.generate(
                f"SelfPlay{uid}", rand=False,
            ),
            battle_format=battle_format,
            start_listening=start_listening,
            log_level=log_level,
        )
        self._checkpoint_path = checkpoint_path
        self._device = device
        self._file_signature: Optional[tuple[int, int]] = None
        self._battle: Optional[AbstractBattle] = None
        # Pool entry name of the loaded checkpoint, None outside a pool.
        self.opponent_name: Optional[str] = None

        self._load_checkpoint()
        self.vector_builder = BrentObservationVectorBuilder()

    def _load_checkpoint(self) -> None:
        """Load weights and pool name from one read of the checkpoint file."""
        stat = os.stat(self._checkpoint_path)
        with open(self._checkpoint_path, "rb") as f:
            data = io.BytesIO(f.read())
        name = read_checkpoint_tag(data)
        data.seek(0)
        self.model = PPO.load(data, device=self._device)
        self.opponent_name = name
        self._file_signature = (stat.st_mtime_ns, stat.st_size)

    def _maybe_refresh(self) -> None:
        """Reload if the checkpoint file changed, to a newer or an older one.

        The pool's copies keep their original modification time, so an older
        opponent arrives with an older time. Any difference means a change.
        """
        try:
            stat = os.stat(self._checkpoint_path)
            if (stat.st_mtime_ns, stat.st_size) != self._file_signature:
                self._load_checkpoint()
        except Exception:
            pass  # missing or half-written file: keep the old model, retry next battle

    def _on_battle_start(self, battle: AbstractBattle) -> None:
        """Report the previous battle, then pick up a newly assigned opponent."""
        previous = self._battle
        self._battle = battle
        if previous is not None and previous.finished and self.opponent_name is not None:
            # The battle is seen from this player's side: the agent won if we lost.
            agent_won = None if previous.won is None else not previous.won
            try:
                append_result(self._checkpoint_path, self.opponent_name, agent_won)
            except OSError as exc:
                print(f"[SelfPlay] could not report a result: {exc}", flush=True)
        self._maybe_refresh()

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Build obs from this battle's perspective, run policy, return order."""
        if self._battle is None or battle.battle_tag != self._battle.battle_tag:
            self._on_battle_start(battle)
        try:
            obs = self.vector_builder.embed_battle(battle)
            mask = self._build_action_mask(battle)

            batched_obs = {
                "observation": np.expand_dims(obs, axis=0),
                "action_mask": np.expand_dims(mask, axis=0),
            }
            action, _ = self.model.predict(batched_obs, deterministic=False)
            action_idx = np.int64(np.asarray(action).reshape(-1)[0])

            order = SinglesEnv.action_to_order(action_idx, battle, fake=False, strict=False)
            return order
        except Exception:
            return self.choose_default_move(battle)

    def _build_action_mask(self, battle: AbstractBattle) -> np.ndarray:
        """Build action mask using the same logic as BrentsRLAgent to avoid
        index mismatches (especially the 5-move overflow bug fix)."""
        return np.array(BrentsRLAgent.get_action_mask(battle), dtype=np.int64)
