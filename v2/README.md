# PokeRL v2, on pikapro

A new start for PokeRL's training, on [pikapro](https://github.com/spedr/pikapro-engine), a Rust simulator of Showdown's Gen 9 battles. Nothing here touches the current training code.

| Part | Where |
|---|---|
| Makes a playable battle from what one player has seen and a guess at the rest, which search needs | `pokerl-core/src/rebuild.rs`, `ledger.rs`, `guess.rs` |
| Damage and speed, Showdown's formula | `pokerl-core/src/damage.rs`, `facts.rs` |
| Chances of a foe's hidden moves, item, ability and Tera type | `pokerl-core/src/sets.rs` |
| The model's inputs (1,612 numbers) | `pokerl-core/src/encode.rs` |
| The model and self-play training | `pokerl/model.py`, `pokerl/train.py` |
| What we change in pikapro | `pikapro.patch`, on commit `bd86e07` |

## Setup

Needs git, [Rust](https://rustup.rs) and Python 3.10 or later with PyTorch and NumPy.

```
python v2/setup_pikapro.py
pip install ./v2/.pikapro/crates/pikapro-py
python v2/pokerl/train.py --minutes 10 --kind both --out runs/both
```

Add `--device cuda --battles 2048` or so on a GPU; neither that nor Windows has been tried yet.

After changing something in `v2/.pikapro`, run `python v2/setup_pikapro.py --save` to put it in the patch.

## Checks

Run these in `v2/.pikapro`. The results are from seeds that weren't used while building.

```
cargo test --release -p pokerl-core --features probe
cargo run --release -p pokerl-core --bin exact 3000 50000
cargo run --release -p pokerl-core --features probe --bin damage_check 30000 50000
cargo run --release -p pokerl-core --bin belief_check 1000
```

**Rebuilt battles** (`exact`). At every decision of random games, the battle is rebuilt from one player's view plus the true hidden facts, then both are played to the end with the same dice. They must match event for event.

| Positions | Played on differently |
|---|---|
| no Zoroark on either team: 808,177 | 24 (0.003%) |
| a Zoroark on a team: 19,543 | 680 (3.5%) |

A foe's Zoroark under an unbroken Illusion can't be told apart from the Pokémon it copies, so the rebuilt battle has the wrong one there. The other 24 haven't been looked into.

**Damage** (`damage_check`). The formula against the rolls inside the simulator, in positions of random games.

| | Right | Wrong |
|---|---|---|
| Damage rolls, 268 attacks | 5,551,589 | 13 |
| Speeds | 6,243,585 | 0 |
| Later hits of Triple Axel | 43,371 | 598 |

The 13 are 8 coin flips of Shell Side Arm between two equal hits and 5 of Beat Up, whose hits are averaged. Left out: Fickle Beam's random doubling, and hits on a Disguise or Ice Face.

**Hidden sets** (`belief_check`), by how many of a foe's moves have been seen, when the foe plays at random:

| Moves seen | Sets that still fit | Hidden moves right | Item right | Ability right |
|---|---|---|---|---|
| 0 | 5.5 | 80.2% | 74.7% | 91.5% |
| 1 | 3.3 | 84.7% | 78.9% | 95.1% |
| 2 | 2.2 | 86.0% | 88.3% | 96.4% |
| 3 | 1.5 | 86.5% | 94.0% | 97.8% |
| 4 | 1.1 | | 97.1% | 98.2% |

It counts 60,000 generated teams. It doesn't yet learn from what a foe did *not* do, or from damage dealt and who moved first.

`compare_python.py` runs PokeRL's Python damage calculator over the same attacks (`JSON=cases.jsonl` makes `damage_check` write them).
