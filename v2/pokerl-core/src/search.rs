//! Looking one turn ahead: what a search needs of the engine.
//!
//! An [`Arena`] plays many battles at once. Where a player must decide,
//! [`Arena::look`] guesses worlds that fit what the player has seen
//! ([`worlds`](crate::worlds)), and [`Arena::play_out`] plays pairs of
//! choices in them and writes what the player would see then. The network
//! that scores those, and the choice itself, are the caller's
//! (`v2/pokerl/search.py`).

use pikapro::{
    Battle, BattleEvent, BattleOptions, BattleRng, Choice, ChoiceError, Format, LegalActions, Seed, SideId, SlotAction, Team,
};
use pikapro_data::MoveId;
use pikapro_rl::encode::Encoder;
use pikapro_rl::env::{hides, shown};
use pikapro_rl::policy::Policy;
use pikapro_rl::space::ActionSpace;
use pikapro_rl::tables::Tables;
use pikapro_rl::vec::{MaskLayout, SwitchBy};
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{HpReport, OwnOverlay, OwnTeam, PlayerView, PublicTracker, Unavailable, ViewConfig};

use crate::clues::Clues;
use crate::encode::Inputs;
use crate::ledger::Ledger;
use crate::rebuild::rebuild;
use crate::worlds::{Sampler, SetPool};

/// Actions of one player (moves, moves with a Tera, switches, pass).
pub const ACTIONS: usize = 15;
/// Guesses tried for one world before giving it up.
const TRIES: u64 = 12;

/// The same number for the same parts, unlike for others.
fn mix(parts: &[u64]) -> u64 {
    parts.iter().fold(0x9E37_79B9_7F4A_7C15, |h, &p| {
        let mut z = (h ^ p).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}

/// The move a choice uses, if it is one.
fn move_of(choice: Choice, own: &OwnOverlay) -> Option<MoveId> {
    match choice {
        Choice::Actions(x) => match x[0] {
            SlotAction::Move { index, .. } => {
                own.mons.iter().find(|m| m.active).and_then(|m| m.moves.get(index as usize).copied())
            }
            _ => None,
        },
        _ => None,
    }
}

/// Everything one player knows at a decision, and nothing else: what the
/// search starts from.
#[derive(Clone, Debug)]
pub struct Known {
    pub me: SideId,
    /// The log both players see.
    pub public: PublicTracker,
    pub ledger: Ledger,
    /// What the battle so far says of the foe's hidden sets.
    pub clues: Clues,
    /// The player's own request and team.
    pub own: OwnOverlay,
    pub own_team: OwnTeam,
    pub team: Team,
}

impl Known {
    /// The player's view.
    pub fn view(&self) -> PlayerView<'_> {
        PlayerView::new(self.me, &self.public, &self.own).with_team(&self.own_team)
    }

    /// A world that fits it, if one of a few guesses does: with the player's
    /// own request just as it is.
    pub fn world(&self, rules: &Rules, sampler: &Sampler<'_>, seed: u64) -> Option<World> {
        for t in 0..TRIES {
            let mut rng = BattleRng::new(Seed::fast(mix(&[seed, t])));
            let guess = sampler.sample(&mut rng);
            let Ok(made) = rebuild(&rules.format, &self.view(), &self.ledger, &guess) else { continue };
            let Ok(battle) = Battle::from_snapshot(rules.format.clone(), &made, BattleOptions::new(Seed::fast(seed))) else {
                continue;
            };
            let mine = OwnOverlay::from_battle(&battle, self.me);
            if !alike(&mine, &self.own) {
                continue;
            }
            let foe = self.me.foe();
            let mut sets: Vec<_> = guess.sides[foe.index()].mons.iter().map(|g| (g.id, g.set.clone())).collect();
            sets.sort_by_key(|s| s.0);
            let team = Team::new(sets.into_iter().map(|s| s.1).collect());
            let mut foe_team = OwnTeam::from_team(&team, &rules.format);
            let foe_own = OwnOverlay::from_battle(&battle, foe);
            foe_team.observe(&foe_own);
            return Some(World { battle, foe_own, foe_team });
        }
        None
    }
}

/// Whether two requests of a player ask the same thing. What the player's
/// own request says of a trap the foe may hold, a guess must explain.
fn alike(a: &OwnOverlay, b: &OwnOverlay) -> bool {
    let trap = |o: &OwnOverlay| o.active[0].map(|x| x.trapped || x.maybe_trapped);
    a.request == b.request && trap(a) == trap(b)
}

/// One guessed battle, at the player's decision.
#[derive(Debug)]
pub struct World {
    pub battle: Battle,
    /// What the foe would see of its own side.
    foe_own: OwnOverlay,
    foe_team: OwnTeam,
}

/// A pair of choices to play out in a world.
#[derive(Clone, Copy, Debug)]
pub struct Play {
    /// Which [`Look`], and which of its worlds.
    pub look: usize,
    pub world: usize,
    /// The player's action, and the foe's (`None` when it has none).
    pub mine: usize,
    pub foe: Option<usize>,
    /// Which dice.
    pub dice: u64,
}

/// Where a [`Play`] led.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Led {
    /// On: the observation is written.
    On,
    /// The battle ended: 1 the player won, -1 it lost, 0 a tie.
    Over(f32),
    /// The world refused the choice (a trap the player can't know of).
    Refused,
}

/// What is the same for every battle.
pub struct Rules {
    pub format: Format,
    pub space: ActionSpace,
    pub inputs: Inputs,
    tables: Tables,
    pub pool: &'static SetPool,
}

impl std::fmt::Debug for Rules {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rules").finish_non_exhaustive()
    }
}

impl Default for Rules {
    fn default() -> Rules {
        Rules::new()
    }
}

impl Rules {
    /// Gen 9 random battles.
    pub fn new() -> Rules {
        let format = Format::gen9_random_battle();
        Rules {
            space: ActionSpace::new(&format),
            inputs: Inputs::new(),
            tables: Tables::for_format(&format),
            pool: SetPool::shared(),
            format,
        }
    }

    /// Draws whole foe teams for what is `known`; without `clues`, every
    /// set that fits what has been shown is as good as another.
    pub fn sampler<'a>(&'a self, known: &'a Known, clues: bool) -> Sampler<'a> {
        let clues = clues.then_some(&known.clues);
        Sampler::new(&self.format, known.view(), &known.ledger, clues, &known.team, self.pool)
    }

    /// The network's numbers for a view.
    pub fn encode(&self, view: &PlayerView<'_>, obs: &mut [f32]) {
        self.inputs.encode(view, &self.tables, obs);
    }

    /// The move that an action chooses, if it is one.
    pub(crate) fn chosen_move(&self, legal: &LegalActions, own: &OwnOverlay, action: usize) -> Option<MoveId> {
        move_of(self.choice(legal, own, action)?, own)
    }

    pub(crate) fn mask(&self, legal: &LegalActions, own: &OwnOverlay, out: &mut [bool]) {
        self.space.fill_player_mask(MaskLayout::Factored, SwitchBy::Position, legal, own, out);
    }

    fn choice(&self, legal: &LegalActions, own: &OwnOverlay, action: usize) -> Option<Choice> {
        self.space.decode_player(MaskLayout::Factored, SwitchBy::Position, legal, own, &[action as i64])
    }
}

/// A player's decision, looked into.
#[derive(Debug)]
pub struct Look {
    pub known: Known,
    /// The player's choices by action.
    choices: [Option<Choice>; ACTIONS],
    pub worlds: Vec<Option<World>>,
    seed: u64,
}

impl Look {
    /// Guesses `worlds` worlds. `legal` is what the player's request shows.
    pub fn new(rules: &Rules, known: Known, legal: &LegalActions, worlds: usize, seed: u64, clues: bool) -> Look {
        let choices = core::array::from_fn(|a| rules.choice(legal, &known.own, a));
        let worlds = {
            let sampler = rules.sampler(&known, clues);
            (0..worlds as u64).map(|w| known.world(rules, &sampler, mix(&[seed, w]))).collect()
        };
        Look { known, choices, worlds, seed }
    }

    /// What the foe sees and can do in world `w`; false if the world is
    /// missing or the foe has nothing to decide.
    pub fn foe(&self, rules: &Rules, w: usize, obs: &mut [f32], mask: &mut [bool]) -> bool {
        mask.fill(false);
        let Some(world) = &self.worlds[w] else {
            obs.fill(0.0);
            return false;
        };
        let foe = self.known.me.foe();
        let view = PlayerView::new(foe, &self.known.public, &world.foe_own).with_team(&world.foe_team);
        rules.inputs.encode(&view, &rules.tables, obs);
        let legal = shown(&world.battle, &world.foe_own, &self.known.public, foe);
        rules.mask(&legal, &world.foe_own, mask);
        mask.iter().any(|&x| x)
    }

    /// Plays `p` out to the next decision of either player, and writes what
    /// the player sees there. The battle that goes on from there comes too.
    pub fn play_out(&self, rules: &Rules, p: &Play, obs: &mut [f32]) -> (Led, Option<Line>) {
        let refused = (Led::Refused, None);
        let Some(world) = &self.worlds[p.world] else { return refused };
        let me = self.known.me;
        let Some(mine) = self.choices.get(p.mine).copied().flatten() else { return refused };
        // The same dice for every pair of choices in a world, so what
        // differs is the choices.
        let mut b = world.battle.fork(Seed::fast(mix(&[self.seed, p.world as u64, p.dice, 1])));
        b.drain_events();
        if b.submit(me, mine).is_err() {
            return refused;
        }
        if let Some(a) = p.foe {
            let legal = b.legal_actions(me.foe());
            let Some(c) = rules.choice(legal, &world.foe_own, a) else { return refused };
            if b.submit(me.foe(), c).is_err() {
                return refused;
            }
        }
        let mut line = Line {
            me,
            battle: b,
            public: self.known.public,
            own: [self.known.own, world.foe_own],
            team: [self.known.own_team, world.foe_team],
        };
        let led = line.read(rules, obs);
        (led, (led == Led::On).then_some(line))
    }
}

/// A guessed battle some way past the decision being looked into.
#[derive(Debug)]
pub struct Line {
    me: SideId,
    battle: Battle,
    public: PublicTracker,
    /// What each sees of its own side, the player first.
    own: [OwnOverlay; 2],
    team: [OwnTeam; 2],
}

impl Line {
    /// Takes in what has happened, and writes what the player sees.
    fn read(&mut self, rules: &Rules, obs: &mut [f32]) -> Led {
        if let Some(r) = self.battle.result() {
            return Led::Over(match r.winner {
                Some(w) if w == self.me => 1.0,
                Some(_) => -1.0,
                None => 0.0,
            });
        }
        for e in self.battle.drain_events() {
            self.public.apply(&e);
        }
        for (k, side) in [self.me, self.me.foe()].into_iter().enumerate() {
            self.own[k] = OwnOverlay::from_battle(&self.battle, side);
            self.team[k].observe(&self.own[k]);
        }
        rules.inputs.encode(&self.view(0), &rules.tables, obs);
        Led::On
    }

    /// The player's view, or the foe's (1).
    fn view(&self, k: usize) -> PlayerView<'_> {
        PlayerView::new(self.side(k), &self.public, &self.own[k]).with_team(&self.team[k])
    }

    fn side(&self, k: usize) -> SideId {
        if k == 0 { self.me } else { self.me.foe() }
    }

    fn legal(&self, k: usize) -> LegalActions {
        shown(&self.battle, &self.own[k], &self.public, self.side(k))
    }

    /// What both can do next, and what the foe sees.
    pub fn see(&self, rules: &Rules, masks: &mut [bool], foe: &mut [f32]) {
        masks.fill(false);
        for (k, mask) in masks.chunks_mut(ACTIONS).enumerate() {
            if !self.battle.legal_actions(self.side(k)).is_waiting() {
                rules.mask(&self.legal(k), &self.own[k], mask);
            }
        }
        rules.inputs.encode(&self.view(1), &rules.tables, foe);
    }

    /// Plays on to the next decision, the player's action first. Where one
    /// turns out not to be allowed (a hidden trap), any other will do.
    pub fn step(&mut self, rules: &Rules, actions: [Option<usize>; 2], obs: &mut [f32]) -> Led {
        for (k, a) in actions.into_iter().enumerate() {
            let side = self.side(k);
            if self.battle.legal_actions(side).is_waiting() {
                continue;
            }
            let choice = a.and_then(|a| rules.choice(&self.legal(k), &self.own[k], a));
            if choice.is_none_or(|c| self.battle.submit(side, c).is_err()) {
                let mut rng = BattleRng::new(Seed::fast(u64::from(self.battle.turn())));
                let c = self.battle.legal_actions(side).sample(&mut rng);
                if self.battle.submit(side, c).is_err() {
                    return Led::Refused;
                }
            }
        }
        self.read(rules, obs)
    }
}

/// One real battle.
#[derive(Debug)]
pub struct Game {
    pub(crate) battle: Battle,
    teams: [Team; 2],
    public: PublicTracker,
    ledger: Ledger,
    clues: [Clues; 2],
    own: [OwnOverlay; 2],
    own_team: [OwnTeam; 2],
    rng: [BattleRng; 2],
    /// The whole battle so far, for the tests of [`live`](crate::live).
    #[cfg(test)]
    pub(crate) log: Vec<BattleEvent>,
    /// Choices refused for what the player couldn't know.
    pub refused: u32,
    /// Choices no request allowed: a mistake of the caller's.
    pub illegal: u32,
}

impl Game {
    /// Battle `seed` of the format, with its own two teams.
    pub fn new(rules: &Rules, generator: &TeamGenerator, seed: u64) -> Game {
        let team = |k| generator.team(seed * 2 + k).expect("a team");
        let teams = [team(0), team(1)];
        let battle = Battle::new(rules.format.clone(), teams.clone(), BattleOptions::new(Seed::fast(mix(&[seed, 2]))))
            .expect("generated teams are legal");
        Game::from_battle(rules, battle, teams, seed)
    }

    fn from_battle(rules: &Rules, battle: Battle, teams: [Team; 2], seed: u64) -> Game {
        let own_team = SideId::BOTH.map(|s| OwnTeam::from_team(&teams[s.index()], &rules.format));
        let mut g = Game {
            battle,
            clues: SideId::BOTH.map(|s| Clues::new(&rules.format, s, &teams[s.index()])),
            teams,
            public: PublicTracker::new(ViewConfig::new(&rules.format).with_hp(HpReport::Percent)),
            ledger: Ledger::new(),
            own: [OwnOverlay::default(); 2],
            own_team,
            rng: [3, 4].map(|k| BattleRng::new(Seed::fast(mix(&[seed, k])))),
            #[cfg(test)]
            log: Vec::new(),
            refused: 0,
            illegal: 0,
        };
        g.read(rules);
        g
    }

    /// Reads what the log and the requests say now.
    fn read(&mut self, rules: &Rules) {
        let events: Vec<BattleEvent> = self.battle.drain_events().collect();
        #[cfg(test)]
        self.log.extend_from_slice(&events);
        for e in &events {
            for (c, own) in self.clues.iter_mut().zip(&self.own) {
                c.apply(&rules.format, rules.pool, e, &self.public, &self.ledger, own);
            }
            self.public.apply(e);
            self.ledger.apply(e, &self.public);
        }
        for s in SideId::BOTH {
            self.own[s.index()] = OwnOverlay::from_battle(&self.battle, s);
            self.own_team[s.index()].observe(&self.own[s.index()]);
        }
    }

    pub fn winner(&self) -> Option<Option<SideId>> {
        self.battle.result().map(|r| r.winner)
    }

    pub fn turn(&self) -> u16 {
        self.battle.turn()
    }

    /// What `me` can choose, as its request shows it.
    pub(crate) fn legal(&self, me: SideId) -> LegalActions {
        shown(&self.battle, &self.own[me.index()], &self.public, me)
    }

    /// Whether `me` has something to decide.
    pub fn asks(&self, me: SideId) -> bool {
        !self.battle.is_over() && !self.battle.legal_actions(me).is_waiting()
    }

    /// What `me` knows.
    pub fn known(&self, me: SideId) -> Known {
        Known {
            me,
            public: self.public,
            ledger: self.ledger,
            clues: self.clues[me.index()].clone(),
            own: self.own[me.index()],
            own_team: self.own_team[me.index()],
            team: self.teams[me.index()].clone(),
        }
    }

    pub(crate) fn observe(&self, rules: &Rules, me: SideId, obs: &mut [f32], mask: &mut [bool]) {
        let view = PlayerView::new(me, &self.public, &self.own[me.index()]).with_team(&self.own_team[me.index()]);
        rules.inputs.encode(&view, &rules.tables, obs);
        mask.fill(false);
        if self.asks(me) {
            rules.mask(&self.legal(me), &self.own[me.index()], mask);
        }
    }

    /// What `policy` does as `me`.
    pub(crate) fn ask(&mut self, rules: &Rules, me: SideId, policy: &dyn Policy) -> Option<usize> {
        let legal = self.legal(me);
        let k = me.index();
        let view = PlayerView::new(me, &self.public, &self.own[k]).with_team(&self.own_team[k]);
        match policy.choose(&view, &legal, &mut self.rng[k]) {
            Choice::Actions(a) => rules.space.encode_slot(&a[0]),
            _ => None,
        }
    }

    /// Both players' actions, where they have one to make.
    pub(crate) fn step(&mut self, rules: &Rules, actions: [Option<usize>; 2]) {
        for me in SideId::BOTH {
            let Some(a) = actions[me.index()].filter(|_| self.asks(me)) else { continue };
            let legal = self.legal(me);
            let own = &mut self.own[me.index()];
            let choice = rules.choice(&legal, own, a).unwrap_or_else(|| {
                self.illegal += 1;
                legal.sample(&mut self.rng[me.index()])
            });
            self.clues[me.index()].choose(move_of(choice, own));
            match self.battle.submit(me, choice) {
                Ok(_) => {}
                Err(ChoiceError::IllegalAction { slot }) if hides(own) => {
                    // The player learns of the trap, and chooses again.
                    self.refused += 1;
                    let Choice::Actions(a) = choice else { unreachable!("a slot's action was refused") };
                    let what = match a[slot as usize] {
                        SlotAction::Move { index, .. } => Unavailable::Move { index },
                        _ => Unavailable::Switch,
                    };
                    own.reject(&self.battle, slot as usize, what);
                }
                Err(_) => {
                    self.illegal += 1;
                    let c = self.battle.legal_actions(me).sample(&mut self.rng[me.index()]);
                    self.battle.submit(me, c).expect("the battle allows it");
                }
            }
        }
        if !self.battle.events().is_empty() || self.battle.is_over() {
            self.read(rules);
        }
    }

    /// The same record with everything `me` can't see replaced: a game whose
    /// battle is the guessed `world`. For the test that nothing hidden
    /// matters to a search.
    pub fn with_hidden_of(&self, world: &World, me: SideId) -> Game {
        let foe = me.foe().index();
        let mut own = self.own;
        own[foe] = world.foe_own;
        own[me.index()] = OwnOverlay::from_battle(&world.battle, me);
        let mut own_team = self.own_team;
        own_team[foe] = world.foe_team;
        Game {
            battle: world.battle.fork(Seed::fast(5)),
            teams: self.teams.clone(),
            public: self.public,
            ledger: self.ledger,
            clues: self.clues.clone(),
            own,
            own_team,
            rng: [6, 7].map(|k| BattleRng::new(Seed::fast(k))),
            #[cfg(test)]
            log: Vec::new(),
            refused: 0,
            illegal: 0,
        }
    }
}

/// Many battles at once, over some threads.
#[derive(Debug)]
pub struct Arena {
    pub rules: Rules,
    pub games: Vec<Game>,
    pub looks: Vec<Look>,
    /// Where the last plays led, for those to go on.
    pub lines: Vec<Option<Line>>,
    generator: TeamGenerator,
    threads: usize,
}

/// Runs `f` on every job, over `threads` threads.
fn each<J: Send>(threads: usize, jobs: Vec<J>, f: impl Fn(J) + Sync) {
    if threads <= 1 || jobs.len() < 2 {
        return jobs.into_iter().for_each(f);
    }
    let mut parts: Vec<Vec<J>> = (0..threads).map(|_| Vec::new()).collect();
    for (k, j) in jobs.into_iter().enumerate() {
        parts[k % threads].push(j);
    }
    std::thread::scope(|scope| {
        for part in parts {
            let f = &f;
            scope.spawn(move || part.into_iter().for_each(f));
        }
    });
}

impl Arena {
    /// A battle for each seed.
    pub fn new(seeds: &[u64], threads: usize) -> Arena {
        let rules = Rules::new();
        let generator = TeamGenerator::new(&rules.format, Mode::Sets).expect("a random format");
        let games = seeds.iter().map(|&s| Game::new(&rules, &generator, s)).collect();
        Arena { rules, games, looks: Vec::new(), lines: Vec::new(), generator, threads: threads.max(1) }
    }

    /// Starts battle `seed` in place of game `k`.
    pub fn restart(&mut self, k: usize, seed: u64) {
        self.games[k] = Game::new(&self.rules, &self.generator, seed);
    }

    /// Values per observation.
    pub fn size(&self) -> usize {
        self.rules.inputs.size()
    }

    /// Both players' observations and masks, game by game.
    pub fn observe(&self, obs: &mut [f32], masks: &mut [bool]) {
        let jobs: Vec<_> = obs.chunks_mut(self.size()).zip(masks.chunks_mut(ACTIONS)).enumerate().collect();
        each(self.threads, jobs, |(k, (obs, mask))| {
            self.games[k / 2].observe(&self.rules, SideId::BOTH[k % 2], obs, mask);
        });
    }

    /// What `policy` does in the seats `who` (`2 * game + side`).
    pub fn ask(&mut self, who: &[usize], policy: &dyn Policy) -> Vec<Option<usize>> {
        who.iter().map(|&k| self.games[k / 2].ask(&self.rules, SideId::BOTH[k % 2], policy)).collect()
    }

    /// Every game's next step: an action for every seat that is asked.
    pub fn step(&mut self, actions: &[Option<usize>]) {
        let rules = &self.rules;
        let jobs: Vec<_> = self.games.iter_mut().zip(actions.chunks(2)).collect();
        each(self.threads, jobs, |(g, a)| g.step(rules, [a[0], a[1]]));
    }

    /// Looks into the decisions of the seats `who`, with a seed for each.
    /// Writes what the foe sees and can do in every world, and whether it
    /// has anything to decide; returns which worlds there are.
    pub fn look(
        &mut self,
        who: &[usize],
        seeds: &[u64],
        worlds: usize,
        clues: bool,
        obs: &mut [f32],
        masks: &mut [bool],
        asked: &mut [bool],
    ) -> Vec<bool> {
        let decisions = who.iter().map(|&k| {
            let (game, me) = (&self.games[k / 2], SideId::BOTH[k % 2]);
            (game.known(me), game.legal(me))
        });
        self.look_at(decisions.collect(), seeds, worlds, clues, obs, masks, asked)
    }

    /// The same for decisions of any battle, each what its player knows and
    /// what its request shows.
    #[allow(clippy::too_many_arguments)]
    pub fn look_at(
        &mut self,
        decisions: Vec<(Known, LegalActions)>,
        seeds: &[u64],
        worlds: usize,
        clues: bool,
        obs: &mut [f32],
        masks: &mut [bool],
        asked: &mut [bool],
    ) -> Vec<bool> {
        let rules = &self.rules;
        let mut looks: Vec<Option<Look>> = decisions.iter().map(|_| None).collect();
        let size = rules.inputs.size();
        let jobs: Vec<_> = decisions
            .into_iter()
            .zip(seeds)
            .zip(&mut looks)
            .zip(obs.chunks_mut(size * worlds).zip(masks.chunks_mut(ACTIONS * worlds)).zip(asked.chunks_mut(worlds)))
            .collect();
        each(self.threads, jobs, |((((known, legal), &seed), look), ((obs, masks), asked))| {
            let l = Look::new(rules, known, &legal, worlds, seed, clues);
            for (w, ((obs, mask), asked)) in obs.chunks_mut(size).zip(masks.chunks_mut(ACTIONS)).zip(asked).enumerate() {
                *asked = l.foe(rules, w, obs, mask);
            }
            *look = Some(l);
        });
        self.looks = looks.into_iter().flatten().collect();
        self.looks.iter().flat_map(|l| l.worlds.iter().map(Option::is_some)).collect()
    }

    /// Plays the pairs of choices out, and if asked to `keep`s the battles
    /// that go on from there as its `lines`, one for each play.
    pub fn play_out(&mut self, plays: &[Play], keep: bool, obs: &mut [f32]) -> Vec<Led> {
        let mut led: Vec<(Led, Option<Line>)> = plays.iter().map(|_| (Led::Refused, None)).collect();
        let jobs: Vec<_> = plays.iter().zip(&mut led).zip(obs.chunks_mut(self.size())).collect();
        each(self.threads, jobs, |((p, led), obs)| {
            let (how, line) = self.looks[p.look].play_out(&self.rules, p, obs);
            *led = (how, line.filter(|_| keep));
            if how != Led::On {
                obs.fill(0.0);
            }
        });
        let (led, lines) = led.into_iter().unzip();
        self.lines = lines;
        led
    }

    /// What both can do next in every line, the player first, and what the
    /// foe sees; nothing where a line is over.
    pub fn see(&self, masks: &mut [bool], foe: &mut [f32]) {
        let jobs: Vec<_> = self.lines.iter().zip(masks.chunks_mut(2 * ACTIONS)).zip(foe.chunks_mut(self.size())).collect();
        each(self.threads, jobs, |((line, masks), foe)| match line {
            Some(l) => l.see(&self.rules, masks, foe),
            None => (masks.fill(false), foe.fill(0.0)).0,
        });
    }

    /// Plays every line on by a decision. `Refused` where there was none.
    pub fn go_on(&mut self, actions: &[[Option<usize>; 2]], obs: &mut [f32]) -> Vec<Led> {
        let mut led = vec![Led::Refused; self.lines.len()];
        let (rules, size) = (&self.rules, self.rules.inputs.size());
        let jobs: Vec<_> = self.lines.iter_mut().zip(actions).zip(&mut led).zip(obs.chunks_mut(size)).collect();
        each(self.threads, jobs, |(((line, a), led), obs)| {
            if let Some(l) = line {
                *led = l.step(rules, *a, obs);
            }
            if *led != Led::On {
                *line = None;
                obs.fill(0.0);
            }
        });
        led
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use pikapro_rl::session::policy_by_name;

    const WORLDS: usize = 4;

    /// Everything a search reads at a decision: the foe's side of each
    /// world, and where some pairs of choices lead.
    pub(crate) fn reading(rules: &Rules, known: Known, legal: &LegalActions, seed: u64) -> (Vec<u32>, Vec<Option<Led>>) {
        let size = rules.inputs.size();
        let look = Look::new(rules, known, legal, WORLDS, seed, true);
        let (mut all, mut led) = (Vec::new(), Vec::new());
        let (mut obs, mut mask) = (vec![0.0; size], [false; ACTIONS]);
        for w in 0..WORLDS {
            let asked = look.foe(rules, w, &mut obs, &mut mask);
            all.extend(obs.iter().map(|x| x.to_bits()).chain(mask.iter().map(|&x| u32::from(x))));
            led.push(look.worlds[w].is_some().then_some(Led::On));
            let foes: Vec<_> = if asked { (0..ACTIONS).filter(|&a| mask[a]).map(Some).collect() } else { vec![None] };
            for mine in (0..ACTIONS).filter(|&a| look.choices[a].is_some()).step_by(2) {
                for &foe in foes.iter().step_by(3) {
                    obs.fill(0.0);
                    let (how, mut line) = look.play_out(rules, &Play { look: 0, world: w, mine, foe, dice: 0 }, &mut obs);
                    led.push(Some(how));
                    all.extend(obs.iter().map(|x| x.to_bits()));
                    // And on from there, both with the last thing they can do.
                    for _ in 0..3 {
                        let Some(l) = &mut line else { break };
                        let mut both = [false; 2 * ACTIONS];
                        l.see(rules, &mut both, &mut obs);
                        all.extend(obs.iter().map(|x| x.to_bits()).chain(both.iter().map(|&x| u32::from(x))));
                        let last = |k: usize| both[k * ACTIONS..][..ACTIONS].iter().rposition(|&x| x);
                        let how = l.step(rules, [last(0), last(1)], &mut obs);
                        led.push(Some(how));
                        all.extend(obs.iter().map(|x| x.to_bits()));
                        line = line.filter(|_| how == Led::On);
                    }
                }
            }
        }
        (all, led)
    }

    /// Nothing the player hasn't seen reaches a search: with the foe's whole
    /// hidden side (sets, unseen Pokémon, exact HP, counters, dice and even
    /// the move it has chosen) swapped for another that fits the same log,
    /// every number a search reads is the same, bit for bit.
    #[test]
    fn hidden_facts_change_nothing() {
        let rules = Rules::new();
        let generator = TeamGenerator::new(&rules.format, Mode::Sets).expect("a random format");
        let policy = policy_by_name("simple_heuristics").expect("it exists");
        let (mut same, mut other, mut differed) = (0, 0, 0);
        for seed in 0..12u64 {
            let mut g = Game::new(&rules, &generator, 7_000_000 + seed);
            for n in 0..400u64 {
                if g.battle.is_over() {
                    break;
                }
                for me in SideId::BOTH.into_iter().filter(|&me| g.asks(me) && n % 5 == seed % 5) {
                    let real = reading(&rules, g.known(me), &g.legal(me), n);
                    let sampler_known = g.known(me);
                    let Some(w) = sampler_known.world(&rules, &rules.sampler(&sampler_known, true), 99 + n) else { continue };
                    let swapped = g.with_hidden_of(&w, me);
                    // (A move the foe has hidden or a trap it may hold can show
                    // in the player's own request, which it has seen.)
                    if g.own[me.index()] != swapped.own[me.index()] {
                        other += 1;
                        continue;
                    }
                    assert!(real == reading(&rules, swapped.known(me), &swapped.legal(me), n), "game {seed}, step {n}");
                    same += 1;
                    // (The swap is a real one: the foe itself sees another game.)
                    let foes = |g: &Game| {
                        let (mut obs, mut mask) = (vec![0.0; rules.inputs.size()], [false; ACTIONS]);
                        g.observe(&rules, me.foe(), &mut obs, &mut mask);
                        obs
                    };
                    differed += u32::from(foes(&g) != foes(&swapped));
                }
                let a = SideId::BOTH.map(|s| if g.asks(s) { g.ask(&rules, s, &*policy) } else { None });
                g.step(&rules, a);
            }
        }
        println!("{same} decisions the same ({differed} where the foe's own view differs), {other} where the player's own request differs");
        assert!(same > 100 && other * 10 < same && differed * 10 > same * 9);
    }

    /// The log's events carry each Pokémon's place in its team, which no
    /// player sees, and the trackers use it to tell them apart. It must not
    /// reach a search either: the same battle with the foe's bench in
    /// another order reads the same.
    #[test]
    fn team_order_changes_nothing() {
        let rules = Rules::new();
        let generator = TeamGenerator::new(&rules.format, Mode::Sets).expect("a random format");
        let policy = policy_by_name("simple_heuristics").expect("it exists");
        let (me, foe) = (SideId::P1, SideId::P2);
        let (mut same, mut switched) = (0, 0);
        for seed in 0..12u64 {
            let mut g = Game::new(&rules, &generator, 7_100_000 + seed);
            let mut teams = g.teams.clone();
            // (Illusion copies the last of the team, so its order shows.)
            if teams[1].sets.iter().any(|s| s.ability == pikapro_data::gen9::abilities::ILLUSION) {
                continue;
            }
            teams[1].sets[1..].reverse();
            let battle =
                Battle::new(rules.format.clone(), teams.clone(), BattleOptions::new(Seed::fast(mix(&[7_100_000 + seed, 2]))));
            let mut h = Game::from_battle(&rules, battle.expect("legal teams"), teams, 7_100_000 + seed);
            let size = rules.inputs.size();
            let see = |g: &Game| {
                let (mut obs, mut mask) = (vec![0.0; size], [false; ACTIONS]);
                g.observe(&rules, me, &mut obs, &mut mask);
                (obs, mask)
            };
            for n in 0..400u64 {
                // (A move that drags out a random Pokémon ends the likeness.)
                if g.battle.is_over() || see(&g) != see(&h) {
                    break;
                }
                if g.asks(me) && n % 3 == 0 {
                    let one = reading(&rules, g.known(me), &g.legal(me), n);
                    assert!(one == reading(&rules, h.known(me), &h.legal(me), n), "game {seed}, step {n}");
                    same += 1;
                }
                let a = SideId::BOTH.map(|s| if g.asks(s) { g.ask(&rules, s, &*policy) } else { None });
                let mut b = a;
                if let Some(x) = a[1]
                    && let Some(Choice::Actions(c)) = rules.choice(&g.legal(foe), &g.own[1], x)
                    && let SlotAction::Switch(_) = c[0]
                {
                    // The same Pokémon, wherever it stands in the other order.
                    switched += 1;
                    let there = |g: &Game, x: usize| match rules.choice(&g.legal(foe), &g.own[1], x) {
                        Some(Choice::Actions(c)) => match c[0] {
                            SlotAction::Switch(to) => Some(g.own[1].mons.iter().nth(to as usize)?.species),
                            _ => None,
                        },
                        _ => None,
                    };
                    b[1] = (0..ACTIONS).find(|&y| there(&h, y) == there(&g, x));
                }
                g.step(&rules, a);
                h.step(&rules, b);
            }
        }
        println!("{same} decisions the same, over {switched} switches of the foe");
        assert!(same > 60 && switched > 30);
    }
}
