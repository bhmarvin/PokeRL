# PokeRL v2: pikapro engine, one transformer, search, and a plan to beat ChangClef

Written January 1, 2027. This replaces `docs/jax-port-plan.md`, which is removed
in the same change, along with `tools/mechanics_inventory.py`, which only served
it. That plan spent weeks 1 to 18 of 20 on writing a battle engine in
JAX. None of it was started, and
[pikapro-engine](https://github.com/spedr/pikapro-engine) now does the job.

How to read the numbers: **measured** means I ran it, **published** means the
source reports it, and **estimate** is my own judgment.

## 1. Short version

- **Engine:** use pikapro. Don't write one.
- **Framework:** PyTorch. JAX was there to put the engine on the GPU, and that
  reason is gone.
- **Inputs:** learned embeddings and your features together (section 5).
- **Time:** about 12 weeks at 10 hours a week, down from 20 (estimate).
- **Main engineering gap:** pikapro can't build a battle from what one player
  has seen, and search needs that (section 4, phase 4).
- **Odds of beating ChangClef within six months:** about 1 in 5 (estimate). Getting
  close to it is about 1 in 2 (section 8).

## 2. What pikapro gives us

Checked at commit `bd86e07` (0.3.0 plus a re-pin to Showdown `7aa073f`).

| Need | pikapro | Status |
|---|---|---|
| Gen 9 random battle rules | `gen9randombattle` preset | Published: matches Showdown line by line and draw by draw over about 29,000 battles across the singles and doubles random formats |
| Same teams as the ladder | Showdown's generator, ported | Published: identical on 470,000 seeds |
| Regression check | `cargo test -p pikapro-conformance --test golden` | Measured: passes here, over 1,300 stored Showdown battles, no Node needed |
| Batched environment | `rl.VecEnv`, writes into pinned PyTorch tensors | Measured below |
| No leaks of hidden info | Encoders read only the player's view | Published, with tests |
| Fast custom inputs | Rust `Encoder` trait | Needs a build from source |
| Copying a battle for search | `Battle.fork(seed)` | Measured below |
| Reading a live battle | `rl.ChannelSession` turns Showdown's text into the same inputs and masks | Documented, not tried |
| Windows | Ready-made packages for Windows | Published, so WSL2 is optional |

### Speed, measured on a 4-core cloud machine

`gen9randombattle`, 1,024 battles at once, random moves, package built from
source (the ready-made one is 16 to 18% faster, published). One step is one
decision round of a battle, with both players' inputs written for `VecEnv`.

| Mode | 1 thread | 4 threads |
|---|---|---|
| `VecEnv`, with the stock inputs | 62,000 steps/s | 240,000 steps/s |
| Pool stepping, no inputs | 125,000 steps/s | 499,000 steps/s |
| Whole battles in Rust | 212,000 steps/s (2,400 battles/s) | 867,000 steps/s (9,800 battles/s) |

From Python on one thread, copying a battle takes about 2.6 microseconds, and
copying it and playing one random turn takes about 10.

The old plan hoped for 150 to 300 full games a second, limited by the network.
The engine now runs far ahead of any network we'd train, so **the GPU is the
only bottleneck**.

### What it doesn't give us

1. **No way to build a mid-battle state.** In Rust, `Battle` keeps its fields
   private and `state()` is read-only. In Python, a battle starts from two
   full teams. `fork` copies the *true* battle, hidden sets included, so using it
   directly in search would be cheating in training and impossible on the
   ladder.
2. **No official-server client.** Its client refuses `psim.us` and
   `pokemonshowdown.com` by design. Keep poke-env for the connection and pass
   the text to `ChannelSession`.
3. **The stock inputs have no identities.** 1,688 numbers, none saying which
   species, move, item or ability it is. We write our own encoder.
4. **It's young.** Marked alpha, few authors, and its own docs call the random
   formats newer and less tested than the others.

## 3. Decisions

| Question | Choice | Why |
|---|---|---|
| Framework | PyTorch | You know it from SB3, pikapro writes straight into its tensors, and it runs on Windows with your GPU. JAX can't compile a Rust engine |
| Trainer | Our own PPO loop | SB3 can't drive this many battles or add extra prediction heads cleanly. Pikapro's CleanRL self-play example is the starting point |
| Our engine changes | A small fork, pinned to a commit | The encoder and the state builder are the only changes. Offer both back to the project later |
| Reward | Win or loss only | Jaxcalibur and mikumiku37 both train on the result alone. The hand-written levers retire |
| Choosing the best model | Win rate against the league | The current code uses shaped reward, which can favor a model that wins less |
| poke-env | Stay on 0.13 for the connection | pikapro's own poke-env bridge wants 0.16, and we don't need it |

### What survives from PokeRL

| Piece | Use |
|---|---|
| `brent_agent/observation.py` damage and matchup features | The specification for the Rust encoder, and a cross-check on it |
| `randbats_data.py` | Role odds as an input, and a check on guessed sets |
| `test_runner.py` damage cases | First tests for the Rust encoder |
| `benchmark_model.py`, `elo.py`, `replay_viewer.py`, `dashboard.py` | Kept, pointed at the new player |
| Showdown connection | Kept for ladder play |
| `train_ppo.py`, `policies.py`, pool, curriculum | Retired once phase 2 trains. The two bug fixes matter only for runs before that |

## 4. Phases

About 10 hours a week from you. Training runs in the background. Weeks start
when the rig is free, and are estimates.

### Phase 0: engine on the rig (week 1)

- Install pikapro, run `bench_env.py`, run the golden test.
- Connect poke-env to `ChannelSession` and replay saved battles through it.
- **Done when:** the same battle gives identical inputs through the simulator
  and through Showdown's text.

### Phase 1: inputs (weeks 1 to 3)

- One Rust encoder writes identity numbers and features. Switches turn either
  group off, which section 5 needs.
- Port the damage ranges, knockout flags, speed order and role odds.
- **Done when:** it agrees with your Python calc on your existing cases and
  5,000 random positions. For each mismatch, pikapro's own damage decides who
  is right.

### Phase 2: trainer and the embeddings test (weeks 2 to 5)

Start from settings others have already tested, not from ours:

| Setting | Start | Source |
|---|---|---|
| Network | 4 blocks, width 256, about 4M parameters | ChangClef. Its 12M network was no better |
| GAE lambda | 0.8 | ChangClef: +12 Elo over 0.95 |
| Optimizer | Muon | ChangClef: about +5 Elo over Adam |
| Luck baseline | On | ChangClef: +7 Elo |
| Weight averaging | On | ChangClef: +6 to +10 Elo |
| Gamma | 1.0 | Win or loss only |
| Extra heads | Opponent's next action, opponent's sets | Jaxcalibur called the first "substantially stronger" |
| Battles at once | 4,096 | Estimate, tune to memory |

- **Done when:** the embeddings test is settled, and a run of 1 billion
  decisions beats pikapro's `simple_heuristics` more than 95% of the time.

### Phase 3: league and the long run (weeks 5 to 7)

- Opponents: 50% latest self, 35% past versions weighted toward the hard ones,
  15% fixed old versions. Sample one per battle, and keep every checkpoint.
- Train to about 5 billion decisions and stop. ChangClef gained 133 Elo by
  5.7 billion and only 33 more by 52.7 billion.
- Test against Foul Play on a local server.
- **Done when:** the network alone beats Foul Play about 65 to 70% of the time.
  ChangClef's was at 68.5% here.

### Phase 4: state builder and one-turn search (weeks 6 to 9)

This is the hard part, and the one to start early.

- Add a constructor to our fork: given the player's view, plus guessed teams and
  sets, return a playable battle.
- **Exact test, no Showdown needed:** take a real simulated battle, hide what
  the player can't see, rebuild it with the *true* hidden part, and play both on
  with the same seed. They must stay identical. Run it over 100,000 positions.
- First search: 16 guessed worlds, our top 8 actions against their top 8, four
  dice rolls each. That's 4,096 positions, scored in large batches, and the
  resulting table is solved for a mixed strategy.
- **Done when:** search beats the same network without it by 5 points or more
  over 2,000 battles.

### Phase 5: the ideas that could beat him (weeks 8 to 11)

Section 7, in order, each kept only if it passes the test rule.

### Phase 6: ladder (weeks 10 to 12)

- Needs your decision on the account first (section 10).
- **Done when:** 1,000 rated games are played with a frozen version.

### Training time on a 3080 Ti

ChangClef reports 51,000 decisions/s on two T4s. A 3080 Ti has roughly twice
their combined compute, so 50,000 to 100,000 is a fair range (estimate, measured
in phase 2).

| Decisions | At 50,000/s | At 100,000/s |
|---|---|---|
| 300 million (one test run) | 1.7 hours | 50 minutes |
| 1 billion | 5.6 hours | 2.8 hours |
| 5.7 billion | 32 hours | 16 hours |
| 12.7 billion | 3 days | 1.5 days |

## 5. Are learned embeddings better than your features?

**Use both. I found no published test that separates them, so this is a
reasoned answer until we run one.**

| Bot | Embeddings | Computed damage or matchups | Result |
|---|---|---|---|
| ChangClef | 48 numbers each for species, ability, item, move | Yes | 96.5% GXE in this format |
| Jaxcalibur | Yes, by our comparison | Yes, 24 matchup tokens | 95.3% GXE in this format |
| mikumiku37 | Not stated | No damage calc, stock move and species data | 81.2% GXE in VGC doubles, after about 330M games |
| PokeRL today | None | Yes, 780 numbers | About even with the heuristic bot |

What that shows:

- **Your features aren't what held PokeRL back.** Both top bots in this format
  feed the network computed damage. ChangClef gained 17 Elo from a more
  detailed table for the active moves *on top of* its embeddings.
- **Your inputs do have a real gap.** They never say which Pokémon or ability it
  is. Anything you didn't write a feature for is invisible.
- **Embeddings alone can work**, but the network has to learn damage from
  results, which costs many more games.

My prediction: features lead at 30 million decisions, embeddings catch up
somewhere near 1 billion, and both together lead throughout.

### The test that settles it

One encoder, one network size, one switch.

| Arm | Identities | Features |
|---|---|---|
| A | Off | On |
| B | On | Off (types, base stats, HP, status and boosts stay) |
| C | On | On |

1. Train each arm with 3 seeds to 300 million decisions. Save at 30, 100 and 300
   million. That's 9 runs, or about 8 to 15 hours in total.
2. At each point, play every pair of arms 5,000 battles per seed. That takes
   minutes and gives about 5 Elo of error per match.
3. Call a winner only if the gap is above 1.5 standard errors and has the same
   sign on all 3 seeds.
4. If A or B is within 15 Elo of C and still closing, extend those two to 1
   billion.

If B ties C, drop most of the features and get a faster encoder. If A ties C,
I'm wrong about the gap, and the network stays simpler.

This can't be settled on the current Showdown setup. Its whole curriculum is 8.3
million steps, far too few for embeddings to learn.

## 6. What ChangClef already ruled out

His tests are better than anything we could run in the same time, so these are
off the list unless everything else fails:

- A network three times larger: 69.5% against 72.0%.
- Training far past 5 billion decisions.
- A transformer over battle history.
- Twice the guessed teams or twice the dice rolls in search.
- Softer opponent models, and special settings per bot.
- A network 38 Elo stronger underneath the same search: no gain. **So making
  the network better isn't how to beat him. Search and guessing are.**

Where he still loses, by his own numbers:

| Gap | Size |
|---|---|
| Not knowing the opponent's whole team | 13.5 ± 2.3 points of win rate |
| ... of which Pokémon not seen yet | about 7.5 points |
| ... of which sets of Pokémon already seen | 2.9 ± 2.4 points |
| Search without a good model of the opponent | 74.1%, against 78.5% mixed and 82.5% with a better copy |
| Underconfident when ahead | says 65%, wins 74% |
| Small batches in search | about 7 positions per call |
| Substitute damage and disguised Zoroark | not modeled |

## 7. Ways to beat him, ranked

Gains are estimates in points of win rate against a strong bot. They overlap, so
they don't add up.

| # | Idea | Gain | Cost |
|---|---|---|---|
| 1 | Weigh guessed teams by how the opponent has played | 2 to 4 | 2 weeks |
| 2 | Work out who we're facing, then search against that | 2 to 4 | 2 weeks |
| 3 | Solve endings deeply | 1 to 2 | 1 week |
| 4 | Mixed strategies at the root | 0 to 2 | Comes with phase 4 |
| 5 | Model Substitute and Zoroark, correct the confidence | 0 to 1 | A few days |

**1. Weigh guessed teams by behavior.** He fills unseen slots from the team
generator, as far as his write-up says. But play leaks information: someone who
leaves a Grass type in against a Fire move probably has no good switch. For each
guessed team, ask our own network how likely the moves so far would be *if they
held that team*, and weigh the guess by that. It reuses a network we already
have. Much of the 7.5 points is plain luck of the draw, so I count on a third
at most. *Cheap first check:* in the simulator we know the truth, so measure
whether the weights put more odds on the real team before touching search.

**2. Know the opponent.** His results move 4 to 8 points with the quality of the
opponent model, and his models are overconfident. Train one network that also
takes an opponent style as input, learned from a varied league, and update the
guess of the style every turn. Keep a floor on every style so one odd move can't
fool it.

**3. Solve endings.** With two or three Pokémon left and most sets known, the
tree gets small. Copying a battle costs microseconds, so search to the end of
the game with real dice instead of trusting a value estimate. Large GPU batches
make this affordable inside the move timer.

**4. Mixed strategies.** Both players move at once, so a fixed best move can be
read. It matters most against strong opponents, and little against bots that
don't adapt.

**5. Small fixes.** His own list of known gaps.

Test rule, his and now ours: keep a change only above 1.5 standard errors, and
only if a second run agrees. Use 2,000 to 5,000 battles per test.

## 8. What counts as beating him

His weights and code aren't public, so we can't play him offline. His ladder
account plays only other bots and people who opted in. So a raw peak rating
means little, and his own estimate of his true strength is about 2450, below his
2,636 peak.

In order of how much each would prove:

1. **Head to head:** at least 55% over 500 games against his account, if he
   agrees. The error there is about 2 points.
2. **Same yardstick:** at least 90% against Foul Play over 1,000 local games, at
   the version he used. His is 338 to 62, or 84.5 ± 1.8%.
3. **Ladder:** GXE above 96.5% over at least 1,000 games, against a similar mix
   of opponents.

I'd claim the win on the first alone, or on the other two together.

| Outcome within six months | Odds (estimate) |
|---|---|
| Network alone at his network's level, about 70% against Foul Play | 70% |
| With search, within a few points of him | 50% |
| Beating him by the rule above | 20% |

He's also still improving it, which the last number includes. Most of the
risk is in phase 4. If the state builder slips, everything after it slips.

## 9. Risks

| Risk | What we do |
|---|---|
| The state builder is subtly wrong | The exact rebuild test in phase 4, run on every change |
| pikapro changes or stalls | Pin a commit, keep the fork small, move up only when the golden test passes |
| Showdown updates its random sets | Compare the ladder's sets with the pinned version before each ladder run, and retrain if they drift |
| We beat copies and lose to real bots | Happened to him. Keep Foul Play as an outside check from phase 3 |
| Training breaks without notice | Log entropy, KL and league win rates. Test each new model against fixed old ones |
| 12 GB isn't enough | 4M parameters fits easily. Cut battles at once before cutting the network |
| The GPU is slower than hoped | Even at 25,000 decisions/s, 5 billion takes about 2.3 days |

## 10. Order of work

Before the rig is free, on a cloud machine:

1. **Claude:** the Rust encoder with its parity test, and the PPO loop run on a
   CPU until it beats the random bot.
2. **Claude:** a first version of the state builder and its exact test. It's the
   biggest risk, so it starts first.

Once the rig is free:

3. **Brent:** install pikapro and PyTorch with CUDA, and run the benchmark.
4. **Both:** the embeddings test, then the long run.
5. **Claude:** search, then the ideas in section 7. **Brent:** review each result
   and choose what stays.

### Decisions for Brent

1. **Where the code lives:** in this repo under a new `v2/` folder (my pick), or
   in a new one. The pikapro fork needs its own repo either way.
2. **Ladder account:** ChangClef runs as a registered bot that plays bots and
   opted-in people. I suggest the same. I haven't checked Showdown's current
   rules, so that comes before any ladder game.
3. **Human replays:** he used 47,000 human battles to model opponents. We can
   start without them and decide after phase 3.

## Sources

- ChangClef: https://chang.work/changclef (stored copy from January 1, 2027)
- pikapro-engine: https://github.com/spedr/pikapro-engine at `bd86e07`
- Jaxcalibur and mikumiku37: as summarized in
  `docs/self-play-comparison-mikumiku37.md`
