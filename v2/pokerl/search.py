"""Looks a few turns ahead before each move.

    python v2/pokerl/search.py runs/v2/model.pt --games 1000
    python v2/pokerl/search.py runs/v2/model.pt --against simple_heuristics
    python v2/pokerl/search.py runs/v2/model.pt --time 200

For a decision the search guesses a few worlds: whole battles that fit what
the player has seen, with the foe's unseen Pokémon and sets filled in from
random battle teams. In each world the network says what the foe would likely
do from its side, the best-looking pairs of choices are played out in the
engine and on from there for a few decisions with the network moving for both
(``--further``), and the network scores where each leads, as the player would
see it.
The choice is the network's own, moved toward what did well.

The search starts from the player's view and the public log alone: the engine
side (``v2/pokerl-core/src/search.rs``) never hands it the real battle, and its
tests swap the foe's hidden side to check that no number changes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from pikapro import _pikapro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pokerl.model import ACTIONS, Model, load, masked  # noqa: E402

BOTS = ("random", "max_base_power", "simple_heuristics")


@dataclass(frozen=True)
class Settings:
    worlds: int = 8
    mine: int = 6  # of the player's actions, the likeliest this many
    foe: int = 4  # and of the foe's
    dice: int = 1  # rolls for each pair of actions
    # How far the scores move the choice away from the network's own: less
    # is further. A score runs from -1, a loss, to 1, a win.
    trust: float = 0.05
    # Let the foe answer the player's plan too, as far as this (0: the foe
    # just plays as the network would).
    answer: float = 0.0
    rounds: int = 32
    # Weigh the guesses by damage, speed and what the foe didn't do (0: go
    # only by what it has shown).
    clues: int = 1
    # Play on from there for this many decisions, both sides moving as the
    # network would, and score those positions too. Each counts for `fade`
    # times the one before it, except that the last one gets the rest.
    further: int = 2
    fade: float = 1.0


class Net:
    """The network's best move, without a search."""

    def __init__(self, model: Model):
        self.model = model.eval()
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def read(self, obs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        batch = 4096 if self.device.type != "cpu" else 512  # what fits a CPU's cache is a third faster
        parts = [self.model(torch.from_numpy(obs[k : k + batch]).to(self.device)) for k in range(0, len(obs), batch)]
        if not parts:
            return torch.zeros(0, ACTIONS), torch.zeros(0)
        return torch.cat([p[0] for p in parts]).cpu(), torch.cat([p[1] for p in parts]).cpu()

    def act(self, arena, who: np.ndarray, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return masked(self.read(obs)[0], torch.from_numpy(masks)).argmax(-1).numpy()


class Bot:
    """One of pikapro's built-in bots."""

    def __init__(self, name: str):
        self.name = name

    def act(self, arena, who, obs, masks) -> np.ndarray:
        return arena.ask(who, self.name)


class Search(Net):
    def __init__(self, model: Model, settings: Settings = Settings(), seed: int = 0):
        super().__init__(model)
        self.settings, self.rng = settings, np.random.default_rng(seed)
        self.moves = self.leaves = self.changed = self.blind = 0

    def act(self, arena, who, obs, masks) -> np.ndarray:
        prior = masked(self.read(obs)[0], torch.from_numpy(masks))
        actions = prior.argmax(-1)
        real = np.flatnonzero(masks.sum(-1) > 1)  # where there is a choice
        for k in range(0, len(real), 64):
            at = real[k : k + 64]
            plan = self.look(arena, who[at], prior[at])[0]
            best = plan.argmax(-1)
            self.changed += int((best != actions[at]).sum())
            actions[at] = best
        return actions.numpy()

    @torch.no_grad()
    def look(self, arena, who: np.ndarray, prior: torch.Tensor, seeds: list[int] | None = None):
        """For the decisions of the seats ``who``, whose network's log
        chances are ``prior``: the searched log chances of each action, and
        each action's score (NaN where it wasn't tried)."""
        s, n = self.settings, len(who)
        if seeds is None:
            seeds = self.rng.integers(0, 2**63, n).tolist()
        obs, masks, asked, fits = arena.look(who, seeds, s.worlds, bool(s.clues))
        fits, asked = torch.from_numpy(fits), torch.from_numpy(asked)
        K, A, B = s.worlds, min(s.mine, ACTIONS), min(s.foe, ACTIONS)

        # The likeliest few of both. Where the foe has no choice, its one
        # column is "none".
        mine_p, mine = prior.topk(A, -1)  # [n, A]
        tried = mine_p > -1e8
        scores = self.read(obs.reshape(n * K, -1))[0]
        foe_p, foe = masked(scores, torch.from_numpy(masks).view(n * K, -1)).view(n, K, -1).topk(B, -1)
        none = (torch.arange(B) == 0).expand(n, K, B)
        foe_p = torch.where(asked[..., None], foe_p, torch.where(none, 0.0, -1e9))
        foe = torch.where(asked[..., None], foe, -1)

        shape = (n, K, A, B, s.dice)
        use = fits.view(n, K, 1, 1, 1) & tried.view(n, 1, A, 1, 1) & (foe_p > -1e8).view(n, K, 1, B, 1)
        use = use.expand(shape)
        look, world, a, b, dice = use.nonzero(as_tuple=True)
        arrays = [look, world, mine[look, a], foe[look, world, b], dice]
        leaf, how, won = arena.play_out(*(x.numpy() for x in arrays), s.further > 0)
        value = torch.from_numpy(won)
        on = np.flatnonzero(how == 0)
        logits, value[on] = self.read(leaf[on])
        self.leaves += len(leaf)
        if s.further:
            value = self.play_on(arena, value, on, logits, look * K * s.dice + world * s.dice + dice)
        self.moves += n

        # The average over the dice, [n, K, A, B], with no score where a
        # world couldn't play the pair.
        total, count = torch.zeros(shape), torch.zeros(shape)
        total[use] = torch.where(torch.from_numpy(how) < 2, value, 0.0)
        count[use] = (torch.from_numpy(how) < 2).float()
        total, count = total.sum(-1), count.sum(-1)
        known = count > 0
        pay = total / count.clamp(min=1)

        def over_foe(chance: torch.Tensor) -> torch.Tensor:
            """Each action's score when the foe plays ``chance``, [n, A]."""
            w = chance[:, :, None] * known  # [n, K, A, B]
            return (w * pay).sum((1, 3)) / w.sum((1, 3)).clamp(min=1e-9)

        reply = foe_p.softmax(-1)
        own_p = mine_p.masked_fill(~tried, -1e9)
        score = over_foe(reply)
        if s.answer > 0:
            # Both sides move from the network's choice toward what does well
            # against the other, and the averages are played.
            mix, answers = own_p.softmax(-1), reply
            sum_mix, sum_reply = mix.clone(), reply.clone()
            for _ in range(s.rounds):
                w = mix[:, None, :, None] * known
                hurt = (w * pay).sum(2) / w.sum(2).clamp(min=1e-9)  # [n, K, B]
                answers = (foe_p - hurt / s.answer).softmax(-1)
                sum_reply += answers
                mix = (own_p + over_foe(sum_reply / sum_reply.sum(-1, keepdim=True)) / s.trust).softmax(-1)
                sum_mix += mix
            score = over_foe(sum_reply / sum_reply.sum(-1, keepdim=True))
        seen = known.any(1).any(-1)  # [n, A]
        self.blind += int((~seen.any(-1)).sum())
        new = own_p + torch.where(seen, score, -1.0) / s.trust
        new = torch.where(seen.any(-1, keepdim=True), new, own_p)
        plan = torch.full((n, ACTIONS), -1e9).scatter(1, mine, new.masked_fill(~tried, -1e9)).log_softmax(-1)
        scores = torch.full((n, ACTIONS), math.nan).scatter(1, mine, torch.where(seen & tried, score, math.nan))
        return plan, scores


    def play_on(self, arena, value: torch.Tensor, on: np.ndarray, logits: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
        """Plays the battles ``on`` further, from where they are worth
        ``value`` and the network would do ``logits``. Those with the same
        number in ``same`` get the same dice."""
        s, left = self.settings, 1.0
        total, last = torch.zeros_like(value), value.clone()
        for _ in range(s.further):
            total, left = total + left * (1 - s.fade) * last, left * s.fade
            if not len(on):
                continue
            masks, foe = arena.see()
            masks = torch.from_numpy(masks[on])
            both = torch.stack([logits, self.read(foe[on])[0]], 1)
            luck = self.rng.gumbel(size=(int(same.max()) + 1, 2, ACTIONS)).astype(np.float32)
            pick = (masked(both.flatten(0, 1), masks.flatten(0, 1)).view_as(both).log_softmax(-1)
                    + torch.from_numpy(luck)[same[on]]).argmax(-1)
            actions = np.full((len(value), 2), -1, dtype=np.int64)
            actions[on] = torch.where(masks.any(-1), pick, -1).numpy()
            obs, how, won = arena.go_on(actions.reshape(-1))
            over = on[how[on] == 1]
            last[over] = torch.from_numpy(won[over])
            on = on[how[on] == 0]
            logits, last[on] = self.read(obs[on])
            self.leaves += 2 * len(on)
        return total + left * last


def wilson(wins: float, games: int, z: float = 1.96) -> tuple[float, float]:
    p, d = wins / games, 1 + z * z / games
    middle, half = p + z * z / (2 * games), z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return (middle - half) / d, (middle + half) / d


def play(one, other, games: int, seed: int = 20_000_003, threads: int = 2, batch: int = 200, tell=None) -> dict:
    """``games`` battles, each pair of teams from both seats. ``one``'s win
    rate, a tie counting half."""
    wins = done = 0.0
    turns = refused = illegal = 0
    for at in range(0, games // 2, batch // 2):
        pairs = range(seed + at, seed + min(at + batch // 2, games // 2))
        arena = _pikapro._Arena([s for s in pairs for _ in range(2)], threads)
        n = 2 * len(pairs)
        # `one` has the first seat of even games and the second of odd ones.
        is_one = (np.arange(2 * n) % 2) == (np.arange(2 * n) // 2 % 2)
        while (arena.results() == 2).any():
            obs, masks = arena.observe()
            asked = masks.any(-1)
            actions = np.full(2 * n, -1, dtype=np.int64)
            for player, here in ((one, is_one), (other, ~is_one)):
                who = np.flatnonzero(asked & here)
                if len(who):
                    actions[who] = player.act(arena, who, obs[who], masks[who])
            arena.step(actions)
        r = arena.results() * np.where(np.arange(n) % 2 == 0, 1, -1)
        wins += ((r + 1) / 2).sum()
        done += n
        c = arena.counts()
        turns, refused, illegal = turns + c[0], refused + c[1], illegal + c[2]
        if tell:
            tell(wins / done, int(done))
    low, high = wilson(wins, int(done))
    return {"win_rate": round(wins / done, 4), "low": round(low, 4), "high": round(high, 4), "games": int(done),
            "turns": round(turns / done, 1), "illegal": illegal}


def clock(model: Model, settings: Settings, moves: int, threads: int, seed: int = 30_000_001) -> dict:
    """Seconds for a decision, one at a time as in a live battle."""
    searcher, spent, net = Search(model, settings), [], Net(model)
    for game in range(10_000):
        arena = _pikapro._Arena([seed + game], threads)
        while arena.results()[0] == 2 and len(spent) < moves + 5:
            obs, masks = arena.observe()
            actions = np.full(2, -1, dtype=np.int64)
            for seat in np.flatnonzero(masks.any(-1)):
                who = np.array([seat])
                if masks[seat].sum() > 1:
                    t = time.perf_counter()
                    actions[seat] = searcher.act(arena, who, obs[who], masks[who])[0]
                    spent.append(time.perf_counter() - t)
                else:
                    actions[seat] = net.act(arena, who, obs[who], masks[who])[0]
            arena.step(actions)
        if len(spent) >= moves + 5:
            break
    ms = 1000 * np.array(spent[5:])
    return {"ms": round(float(ms.mean()), 1), "ms_95": round(float(np.percentile(ms, 95)), 1),
            "leaves": round(searcher.leaves / max(searcher.moves, 1)), "moves": len(ms)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--against", nargs="+", default=["itself", "simple_heuristics"],
                   help="'itself' (the same model without a search), 'search:clues=0' or the like (the same search with "
                   f"other settings), {', '.join(BOTS)} or a saved model")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--plain", action="store_true", help="play the bots without the search too, on the same battles")
    p.add_argument("--time", type=int, default=0, help="only time this many moves")
    p.add_argument("--threads", type=int, default=torch.get_num_threads())
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=20_000_003, help="the first battle's")
    for name, value in asdict(Settings()).items():
        p.add_argument(f"--{name}", type=type(value), default=value)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model = load(args.model, args.device)
    settings = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    print(json.dumps(asdict(settings)), flush=True)
    if args.time:
        print(json.dumps(clock(model, settings, args.time, args.threads)), flush=True)
        return
    for name in args.against:
        if name.startswith("search:"):
            changed = dict(x.split("=") for x in name[7:].split(","))
            changed = {k: type(getattr(settings, k))(v) for k, v in changed.items()}
            other = Search(model, replace(settings, **changed), seed=1)
        else:
            other = Net(model) if name == "itself" else Bot(name) if name in BOTS else Net(load(name, args.device))
        if args.plain and name != "itself" and not name.startswith("search:"):
            print(json.dumps({"player": "model", "other": name, **play(Net(model), other, args.games, args.seed, args.threads)}), flush=True)
        searcher = Search(model, settings)
        t = time.time()
        r = play(searcher, other, args.games, args.seed, args.threads)
        moves = max(searcher.moves, 1)
        print(json.dumps({"player": "search", "other": name, **r, "changed": round(searcher.changed / moves, 3),
                          "leaves": round(searcher.leaves / moves), "blind": searcher.blind,
                          "ms_batched": round(1000 * (time.time() - t) / moves, 1)}), flush=True)


if __name__ == "__main__":
    main()
