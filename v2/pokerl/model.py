"""The policy and value network.

It reads the ``"pokerl"`` observation (``v2/pokerl-core/src/encode.rs``): 12
Pokémon rows of the same shape, then what belongs to the two active ones, the
sides and the field. One small network reads every move, one every Pokémon,
and the actions are scored from the move or the Pokémon they use, so what is
learned about a move in one slot holds in all.

Three kinds of model come from the one observation, to compare them:

* ``features``: fixed facts and calculated damage, no learned embeddings
  (PokeRL's way);
* ``embeddings``: learned embeddings of every species, ability, item and
  move, without the fixed facts and the calculations (ChangClef's way);
* ``both``.
"""

from __future__ import annotations

import numpy as np
import torch
from pikapro import _pikapro
from torch import nn

ROWS, MOVES, ACTIONS = 6, 4, 15
KINDS = ("features", "embeddings", "both")
PASS, SWITCH = 14, 8


def mlp(inside: int, *sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in sizes:
        layers += [nn.Linear(inside, size), nn.LayerNorm(size), nn.ReLU()]
        inside = size
    return nn.Sequential(*layers)


class Model(nn.Module):
    def __init__(self, columns: list[str], kind: str = "both", width: int = 128):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind is one of {KINDS}, not {kind!r}")
        self.config = {"columns": list(columns), "kind": kind, "width": width}
        calc, learned = kind != "embeddings", kind != "features"
        keep = [c for c in columns if calc or ".calc_" not in c]
        where = {c: k for k, c in enumerate(columns)}
        rows = [f"{side}{k}" for side in ("own", "foe") for k in range(ROWS)]

        def index(name: str, groups: list[list[str]]) -> None:
            self.register_buffer(name, torch.tensor([[where[c] for c in g] for g in groups]), persistent=False)

        # One move of a row: what the row says of it, then the calculations.
        of_move = [c.split(".", 1)[1] for c in keep if c.startswith("own0.")]
        own = [c for c in of_move if c.startswith("move0_") and c != "move0_id"]
        hits = [c for c in of_move if c.startswith(("calc_out0_", "calc_in0_"))]
        self.in_move = len([c for c in hits if c.startswith("calc_in")])

        def nth(names: list[str], k: int) -> list[str]:
            return [n.replace("move0_", f"move{k}_").replace("out0_", f"out{k}_").replace("in0_", f"in{k}_") for n in names]

        out = [c for c in hits if c.startswith("calc_out")]
        index("i_moves", [[f"{r}.{n}" for n in nth(own + out, k)] for r in rows for k in range(MOVES)])
        index("i_move_ids", [[f"{r}.move{k}_id" for k in range(MOVES)] for r in rows])
        index("i_kinds", [[f"{r}.{n}_id" for n in ("species", "ability", "item")] for r in rows])
        per_move = {n for k in range(MOVES) for n in nth(own + out, k)} | {f"move{k}_id" for k in range(MOVES)}
        rest = [n for n in of_move if n not in per_move and not n.endswith("_id")]
        index("i_mons", [[f"{r}.{n}" for n in rest] for r in rows])
        index("i_last", [[c for c in keep if "_active." in c and c.endswith("_id")]])
        other = [c for c in keep if c.split(".")[0] not in rows and not c.endswith("_id")]
        index("i_other", [other])
        # What Terastallizing now would change about each of the four moves.
        tera = [c.split(".", 1)[1] for c in keep if c.startswith("tera.calc_out0_")]
        index("i_tera", [[f"tera.{n}" for n in nth(tera, k)] for k in range(MOVES)] if tera else [[]] * MOVES)

        facts = _pikapro._pokerl_statics()
        species, moves = (torch.from_numpy(np.array(facts[k][1])) for k in ("species", "moves"))
        self.register_buffer("species_facts", species if calc else species[:, :0], persistent=False)
        self.register_buffer("move_facts", moves if calc else moves[:, :0], persistent=False)

        def embedding(count: int, size: int) -> nn.Embedding | None:
            return nn.Embedding(count, size, padding_idx=0) if learned else None

        self.species = embedding(len(species), 32)
        self.ability = embedding(facts["abilities"], 16)
        self.item = embedding(facts["items"], 16)
        self.move = embedding(len(moves), 32)
        e = int(learned)

        half = width // 2
        self.move_size = self.move_facts.shape[1] + 32 * e
        self.read_move = mlp(self.move_size + len(own + out), width, half)
        mon = len(rest) + self.species_facts.shape[1] + 64 * e + 2 * half
        self.read_mon = mlp(mon, 2 * width, width)
        together = 6 * width + len(other) + self.i_last.shape[1] * self.move_size
        self.read_all = mlp(together, 4 * width, 2 * width)
        self.score_move = nn.Sequential(nn.Linear(2 * width + half + len(tera), width), nn.ReLU(), nn.Linear(width, 2))
        self.score_switch = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))
        for last in (self.score_move[-1], self.score_switch[-1]):
            nn.init.orthogonal_(last.weight, 0.01)
            nn.init.zeros_(last.bias)

    def look_up_move(self, ids: torch.Tensor) -> torch.Tensor:
        facts = self.move_facts[ids]
        return facts if self.move is None else torch.cat([facts, self.move(ids)], -1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores of the 15 actions (before the mask) and the value, from
        -1, a loss, to 1, a win."""
        n = len(x)
        ids = self.i_move_ids
        moves = self.look_up_move(x[:, ids.flatten()].long()).view(n, 2 * ROWS, MOVES, -1)
        facts = x[:, self.i_moves.flatten()].view(n, 2 * ROWS, MOVES, -1)
        moves = self.read_move(torch.cat([moves, facts], -1))

        kinds = x[:, self.i_kinds.flatten()].long().view(n, 2 * ROWS, 3)
        parts = [x[:, self.i_mons.flatten()].view(n, 2 * ROWS, -1), self.species_facts[kinds[..., 0]]]
        if self.species is not None:
            parts += [self.species(kinds[..., 0]), self.ability(kinds[..., 1]), self.item(kinds[..., 2])]
        mons = self.read_mon(torch.cat([*parts, moves.amax(2), moves.mean(2)], -1))

        own, foe = mons[:, :ROWS], mons[:, ROWS:]
        last = self.look_up_move(x[:, self.i_last[0]].long()).flatten(1)
        bench = [f(t[:, 1:]) for t in (own, foe) for f in (lambda t: t.amax(1), lambda t: t.mean(1))]
        whole = self.read_all(torch.cat([own[:, 0], foe[:, 0], *bench, x[:, self.i_other[0]], last], -1))

        tera = x[:, self.i_tera.flatten().long()].view(n, MOVES, -1)
        each = whole[:, None].expand(-1, MOVES, -1)
        by_move = self.score_move(torch.cat([each, moves[:, 0], tera], -1)).flatten(1)
        each = whole[:, None].expand(-1, ROWS, -1)
        by_mon = self.score_switch(torch.cat([each, own], -1))[..., 0]
        scores = torch.cat([by_move, by_mon, by_mon.new_zeros(n, 1)], -1)
        return scores, torch.tanh(self.value(whole)[:, 0])


def masked(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log chances of the allowed actions; rows with none allow passing."""
    none = ~mask.any(-1, keepdim=True)
    mask = mask | (none & (torch.arange(ACTIONS, device=mask.device) == PASS))
    return torch.log_softmax(scores.masked_fill(~mask, -1e9), -1)


def save(model: Model, path: str) -> None:
    torch.save({"config": model.config, "weights": model.state_dict()}, path)


def load(path: str, device: str = "cpu") -> Model:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Model(**saved["config"]).to(device)
    model.load_state_dict(saved["weights"])
    return model


def player(model: Model, greedy: bool = True):
    """The model as a policy for ``pikapro.rl.eval.evaluate``."""
    device = next(model.parameters()).device

    @torch.no_grad()
    def act(step, env):
        model.eval()
        scores, _ = model(torch.as_tensor(np.array(step["obs"][:, 0]), device=device))
        chances = masked(scores, torch.as_tensor(np.array(step["masks"][:, 0]), device=device))
        picked = chances.argmax(-1) if greedy else torch.multinomial(chances.exp(), 1)[:, 0]
        return picked.cpu().numpy()

    return act
