# PokeRL v2, on pikapro

A new start for PokeRL's training, on [pikapro](https://github.com/spedr/pikapro-engine), a Rust simulator of Showdown's Gen 9 battles. Nothing here touches the current training code.

| Part | Where |
|---|---|
| Makes a playable battle from what one player has seen and a guess at the rest, which search needs | `pokerl-core/src/rebuild.rs`, `ledger.rs`, `guess.rs` |
| Damage and speed, Showdown's formula | `pokerl-core/src/damage.rs`, `facts.rs` |
| Chances of a foe's hidden moves, item, ability and Tera type | `pokerl-core/src/sets.rs` |
| The model's inputs (1,612 numbers) | `pokerl-core/src/encode.rs` |
| The model and self-play training | `pokerl/model.py`, `pokerl/train.py` |
| What damage, speed and silence say of a foe's hidden item, ability and stats | `pokerl-core/src/clues.rs` |
| Guesses whole worlds that fit what a player has seen, and plays pairs of moves out in them | `pokerl-core/src/worlds.rs`, `search.rs` |
| The search, which looks a few turns ahead before each move | `pokerl/search.py` |
| Reads a battle from a Showdown server's text, as one player | `pokerl-core/src/live.rs` |
| Plays a person on a Showdown server | `pokerl/play.py` |
| What we change in pikapro | `pikapro.patch`, on commit `bd86e07` |

## Setup

Needs git, [Rust](https://rustup.rs) and Python 3.10 or later with PyTorch and NumPy.

```
python v2/setup_pikapro.py
pip install ./v2/.pikapro/crates/pikapro-py
python v2/pokerl/train.py --minutes 10 --kind both --out runs/both
```

Add `--device cuda --battles 2048` or so on a GPU; neither that nor Windows has been tried yet. To pick a model size, `python v2/pokerl/train.py --speed 128 256 384 512 --device cuda --battles 1024` trains each width for a minute and prints its speed and memory.

After changing something in `v2/.pikapro`, run `python v2/setup_pikapro.py --save` to put it in the patch.

## Checks

Run these in `v2/.pikapro`. The results are from seeds that weren't used while building.

```
cargo test --release -p pokerl-core --features probe
cargo run --release -p pokerl-core --bin exact 3000 50000
cargo run --release -p pokerl-core --features probe --bin damage_check 30000 50000
cargo run --release -p pokerl-core --bin belief_check 1000
cargo run --release -p pokerl-core --bin clues_check 1500 9000000
cargo run --release -p pokerl-core --bin worlds 50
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

It counts 60,000 generated teams, and goes only by what a foe has shown.

**Clues** (`clues_check`). The search also learns from what a foe did without saying why: how much damage it dealt and took, who moved first, and what should have happened but didn't (no Leftovers healing, no Life Orb recoil, no hurt from Stealth Rock, a different move under a Choice item). In 1,500 battles between simple heuristics bots, for a foe that hasn't shown its item or ability yet, without the clues and with them:

| | Turns it has been out | First guess right | Chance given to the truth |
|---|---|---|---|
| Item | 0 to 1 | 74.0% → 78.9% | 70.2% → 75.2% |
| | 2 to 3 | 74.8% → **91.4%** | 72.6% → 90.0% |
| | 4 or more | 79.7% → **97.2%** | 77.8% → 96.3% |
| Ability | 0 to 1 | 92.6% → 93.7% | 91.6% → 92.8% |
| | 2 to 3 | 95.4% → 96.4% | 94.7% → 96.0% |
| | 4 or more | 97.2% → 97.8% | 96.4% → 97.3% |
| Item, ability and all four moves | 0 to 1 | | 40.0% → 43.0% |
| | 2 to 3 | | 52.7% → 60.0% |
| | 4 or more | | 60.2% → 67.2% |

It read 259,811 clues. No set explained 318 of them, which then teach nothing, and 9 spoke clearly against the truth. In battles without a Zoroark it was 142 and 2. Hidden moves and the unseen Pokémon stay guesses: no damage or speed tells of them.

`compare_python.py` runs PokeRL's Python damage calculator over the same attacks (`JSON=cases.jsonl` makes `damage_check` write them).

## First training runs

Three small models (about 1 million weights), each trained by self-play from nothing for 45 minutes on one CPU core, with the same settings and the same seed. They read the same inputs and differ in what they're allowed to use:

* **features**: fixed facts of each Pokémon and move, plus the calculated damage, speed and knockout chances. PokeRL's approach, with the new inputs.
* **embeddings**: a learned vector for every species, ability, item and move in place of those.
* **both**.

Win rates over 2,000 games each, best move only (give or take 2 points):

| | Decisions trained on | random | max base power | simple heuristics |
|---|---|---|---|---|
| features | 1.30 million | 99.4% | 96.3% | 80.3% |
| embeddings | 1.32 million | 95.6% | 62.6% | 21.1% |
| both | 1.15 million | 99.1% | 93.2% | 72.0% |

Against each other: features beat embeddings in 91.6% of games and both in 61.0%; both beat embeddings in 88.4%.

What this does and doesn't show:

* The training loop works, and the features make learning far faster.
* It says nothing yet about long training. Embeddings have to be learned from play, and a million decisions is very little: real runs are hundreds of times longer. That comparison needs the GPU.
* It's one seed each. The gap between features and embeddings is too large to be luck; the one between features and both may not be.
* Beating the random bot is a low bar. Untrained, two of the three already won about 80% against it, because they prefer attacking to switching.
* The bots are pikapro's own. Nothing here has played on Showdown.

## The search

```
python v2/pokerl/search.py runs/v2/model.pt --games 1000 --plain
python v2/pokerl/search.py runs/v2/model.pt --time 200
```

Before each move it:

1. guesses 8 worlds: whole battles that fit what the player has seen, with the foe's unseen Pokémon, sets and exact HP filled in;
2. asks the network, in each world, what the foe would likely do from its own side;
3. plays the player's 6 likeliest actions against the foe's 4 likeliest in the engine;
4. plays each of those on for 2 more decisions, with the network moving for both sides (`--further`);
5. lets the network score where each pair leads, from what the player would see there;
6. moves the network's own choice toward the actions that did well. `--trust` says how far.

In step 4 nobody searches: both sides draw their moves from the network, each from its own view. The search believes the foe plays like the network.

**Looking further wins more.** With the 2-hour model and the clues, over 2,000 games for each number:

| The search | Against itself without the search | Against simple heuristics | Against the search one turn ahead |
|---|---|---|---|
| one turn (`--further 0`) | 68.2% (66.1 to 70.2) | 92.7% (91.5 to 93.8) | |
| 2 decisions further, the default | **77.1%** (75.2 to 78.9) | **94.0%** (92.9 to 95.0) | **57.2%** (55.1 to 59.4) |

The gain against the bot is small enough to be luck; the other two aren't. It takes about 4 times as long per move. Shorter trials against the one-turn search chose the setting, on other battles:

| | Games | Win rate |
|---|---|---|
| `--further 1` | 300 | 56.0% (50.3 to 61.5) |
| **`--further 2`**, the default | 700 | 61.4% (57.8 to 65.0) |
| `--further 4` | 300 | 54.3% (48.7 to 59.9) |
| `--further 2 --trust 0.03` | 300 | 60.3% (54.7 to 65.7) |
| `--further 2 --trust 0.08` | 300 | 52.3% (46.7 to 57.9) |
| `--further 2 --worlds 16` | 300 | 55.0% (49.3 to 60.5) |
| `--further 2 --fade 0.5`, where the nearer scores count too | 400 | 53.5% (48.6 to 58.3) |

These are too few games to rank the close ones. The fresh battles came out below the trial that picked the setting, as they usually do.

**What one turn adds.** These are from before the search looked further. Each model with and without the search, on battles that weren't used to choose the settings. Each pair of teams is played from both seats, best move only, and the brackets hold the 95% range. Simple heuristics is the strongest built-in bot.

| Model | Games each | Against itself without the search | Against simple heuristics, without | With the search |
|---|---|---|---|---|
| trained 45 minutes (*features*, above) | 2,000 | **73.9%** (71.9 to 75.8) | 82.7% (81.0 to 84.3) | **90.1%** (88.7 to 91.3) |
| 80 minutes | 1,000 | **69.4%** (66.5 to 72.2) | 86.0% (83.7 to 88.0) | **91.6%** (89.7 to 93.2) |
| 2 hours | 2,000 | **66.9%** (64.8 to 68.9) | 88.8% (87.3 to 90.1) | **92.4%** (91.2 to 93.5) |

The search helps every time, and less as the model gets better: a stronger model already finds more of these moves by itself. It changes the model's own move about one time in six to nine.

Guessing twice as many worlds and trying more moves in each (3.4 times the work) added nothing clear: 70.5% against 69.4%, on the same 1,000 battles.

**Better guesses don't win more games yet.** The table above is from before the search used the clues. These games still look one turn ahead. With the 2-hour model, over 2,000 games for each number:

| The search | Against itself without the search | Against simple heuristics |
|---|---|---|
| guesses by what has been shown (`--clues 0`) | 66.9% (64.8 to 68.9) | 92.4% (91.2 to 93.5) |
| guesses by the clues too, the default | 68.2% (66.1 to 70.2) | 92.7% (91.5 to 93.8) |
| is told the true sets of the Pokémon it has seen | 71.5% (69.5 to 73.4) | 92.9% (91.7 to 94.0) |
| is told the foe's whole team | 72.9% (70.9 to 74.8) | 92.1% (90.8 to 93.2) |

Played directly against each other (`--against search:clues=0`), the search with the clues won **50.5%** (48.3 to 52.6) of 2,000 games against the one without: a tie. The last two rows are a test only, with the truth put in place of the guesses; that code isn't here. They show how little there is to win this way: a few points against itself, and nothing against the bot. The clues stay on because their guesses are clearly more often right and cost nothing to speak of.

Settings tried before that, one turn ahead, in 400 games each on other battles, with the win rate against itself and against simple heuristics:

| `--trust` | | |
|---|---|---|
| 0.03 | 77.8% | 88.5% |
| **0.05**, the default | 76.5% | 89.8% |
| 0.1 (200 games) | 68.0% | 92.5% |
| 0.2 | 60.8% | 87.8% |

Letting the foe answer the player's plan too (`--answer 0.1`) didn't help: 73.0% against itself.

**Time per move**, one decision at a time on a 2.8 GHz server CPU: about 100 ms on one core and 57 ms on four, where one turn ahead takes 25 ms and 15 ms. One move in twenty takes longer than 130 ms on one core.

What this doesn't show: nothing has played on Showdown or against people, these are small models, and against itself the search knows exactly how its foe thinks, so the bot is the fairer test.

**It sees only what the player has seen.** The search takes the player's view and the public log, never the real battle. Three tests (`cargo test`) hold it to that:

* The foe's whole hidden side is swapped for another that fits the same log: sets, unseen Pokémon, exact HP, counters, dice and the move it has already chosen. Every number the search reads stays the same, bit for bit, at 109 decisions of 12 games. The foe's own view did change at all 109.
* The clues come out the same whether they're read from the engine's log or from one that gives the foe's HP only as the percentage a player sees, over 120 battles.
* The same battle with the foe's bench in another order reads the same at 84 decisions, over 57 switches of the foe. The engine's log carries each Pokémon's place in its team, which a player never sees.

**The guesses fit** (`worlds`): 19,048 of 19,056 worlds at 2,382 decisions, and one decision had none, where the network's own move is played. A world takes 60 µs to make and a pair of moves 27 µs to play, on one core.

## Playing against it

`pokerl/play.py` joins a Showdown server and takes gen 9 random battle challenges from the names you give it. It leaves everyone else's alone, never looks for a game itself, goes back to a battle after a lost connection, and stays for the next one. Ctrl+C stops it. Besides the setup above it needs `poke-env` and `requests`.

**On Showdown itself**, from any phone or computer:

```
python v2/pokerl/play.py runs/v2/model.pt --accept YourName --server official
```

Then challenge **Sparring Bot v2** to a `[Gen 9] Random Battle`. The bot joins without an account, under a name nobody has registered (`--name` changes it). If Showdown won't give it that name, it stops and says so. This follows Showdown's published source but **hasn't been tried on the official server yet**.

**On your own computer**, with the small server that comes with pikapro:

```
cd v2/.pikapro
cargo run --profile release-server -p pikapro-showdown-server
```

and in a second window, from the repository's folder:

```
python v2/pokerl/play.py runs/v2/model.pt --accept YourName
```

That server has no web page of its own: it's what the tests below play on.

### On Windows

None of this has been run on Windows yet. In PowerShell, with [Git](https://git-scm.com), [Rust](https://rustup.rs) (its installer also asks for Microsoft's C++ build tools) and Python 3.10 or later:

```
git clone -b claude/v2-play https://github.com/bhmarvin/pokerl.git
cd pokerl
py -m venv .venv
.venv\Scripts\python -m pip install torch numpy requests poke-env==0.13.0
.venv\Scripts\python v2\setup_pikapro.py
.venv\Scripts\python -m pip install .\v2\.pikapro\crates\pikapro-py
.venv\Scripts\python v2\pokerl\play.py model.pt --accept YourName --server official
```

`model.pt` is the trained model; it isn't in the repository. The bot thinks on the processor, so the graphics card doesn't matter here.

### Checks

**It sees the same game** (`cargo test`, `live.rs`). The bot learned from battles inside the engine, and on a server it gets text. So battles are played both ways at once, and at every decision the text must give the same inputs, the same allowed moves, the same clues and the same search, bit for bit. Over 500 battles between simple heuristics bots that was so at all 22,677 decisions, 5,687 of which the search looked into. One battle stopped early there, where a hidden trap refused a switch. The text is pikapro's own rendering of Showdown's format: no log from the official server has been read.

**It plays** (`play_check.py`, with the server above running). The 2-hour model with its search, over the websocket, one challenge after another:

| Against | Games | Won |
|---|---|---|
| pikapro's simple heuristics | 400 | **94.2%** (91.5 to 96.1); 94.0% inside the engine, above |
| poke-env's own simple heuristics player | 300 | **92.3%** (88.8 to 94.8) |

The server refused none of its choices, and no request went unanswered. A move took about 100 ms on one core.

Also there: it leaves a stranger's challenge and another format alone, and after losing its connection mid-battle it comes back and finishes.
