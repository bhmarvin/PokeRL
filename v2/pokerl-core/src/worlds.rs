//! Guessed worlds: full battles that fit everything one player has seen.
//!
//! [`sample`] fills in a [`Guess`] from the player's [`PlayerView`], the
//! [`Ledger`] and the player's own team, and from nothing else: the real
//! battle isn't among its arguments, so what the player can't see can't
//! get in. The foe's sets come from [`SetPool`], every set of many
//! generated teams, so a set is drawn as often as the generator makes it
//! among those that fit what has been shown.

use std::collections::HashMap;
use std::sync::OnceLock;

use pikapro::rebuild::{QueuedAction, QueuedKind, fresh_pokemon};
use pikapro::{BattleRng, Format, PokemonSet, Position, SideId, Team};
use pikapro_data::gen9::{abilities as a, items as i, moves as m};
use pikapro_data::{Dex, MoveCategory, MoveId, SpeciesId, Type};
use pikapro_protocol::details_species;
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{
    AbilityState, HpView, MonFlags, MonView, MoveOutcome, OwnMoves, OwnRequest, PlayerView, PublicVolatiles as V,
    StatusKind, TurnAction,
};

use crate::clues::{Clues, Kind, hp_range};
use crate::guess::{Guess, MonGuess};
use crate::ledger::Ledger;

/// Teams generated for [`SetPool::shared`].
pub const TEAMS: u64 = 40_000;
const RAMPAGES: [MoveId; 4] = [m::OUTRAGE, m::PETAL_DANCE, m::THRASH, m::RAGING_FURY];

/// Every set of many generated teams, whole, by species.
#[derive(Debug)]
pub struct SetPool {
    /// In the order they were made, so a random one is a random team slot.
    sets: Vec<PokemonSet>,
    /// By the species its details show, the sets of it.
    of: Vec<Vec<u32>>,
    /// The different [`Kind`]s of each of those lists, and every set's.
    kinds: Vec<Vec<Kind>>,
    kind: Vec<u16>,
}

impl SetPool {
    /// The sets of `teams` generated teams.
    pub fn new(format: &Format, teams: u64) -> SetPool {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
        let parts: Vec<Vec<PokemonSet>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        let g = TeamGenerator::new(format, Mode::Sets).expect("a random format");
                        // Far from the seeds that battles use.
                        (t * teams / threads..(t + 1) * teams / threads)
                            .filter_map(|s| g.team(s + (1 << 41)).ok())
                            .flat_map(|t| t.sets)
                            .collect()
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().expect("a worker")).collect()
        });
        let sets = parts.concat();
        let mut of = vec![Vec::new(); format.dex.species.len()];
        for (k, s) in sets.iter().enumerate() {
            of[details_species(s.species).0 as usize].push(k as u32);
        }
        let mut kind = vec![0; sets.len()];
        let kinds = of
            .iter()
            .map(|list| {
                let mut kinds: Vec<Kind> = Vec::new();
                let mut alike: HashMap<_, u16> = HashMap::new();
                for &k in list {
                    let s = &sets[k as usize];
                    kind[k as usize] = *alike.entry((s.item, s.ability, s.investment, s.nature, s.level)).or_insert_with(|| {
                        let new = Kind::of(format, s);
                        kinds.iter().position(|x| *x == new).unwrap_or_else(|| {
                            kinds.push(new);
                            kinds.len() - 1
                        }) as u16
                    });
                }
                kinds
            })
            .collect();
        SetPool { sets, of, kinds, kind }
    }

    /// The pool of Gen 9 random battles, made on first use (a few seconds)
    /// and kept.
    pub fn shared() -> &'static SetPool {
        static POOL: OnceLock<SetPool> = OnceLock::new();
        POOL.get_or_init(|| SetPool::new(&Format::gen9_random_battle(), TEAMS))
    }

    /// The sets a Pokémon shown as `species` can have started with: its own,
    /// or those of the forme it changed from (the one with the closest name,
    /// so Ogerpon-Wellspring-Tera is an Ogerpon-Wellspring).
    fn of(&self, dex: &Dex, species: SpeciesId) -> &[u32] {
        self.home(dex, species).map_or(&[], |s| &self.of[s as usize])
    }

    /// The species those sets are listed under.
    pub fn home(&self, dex: &Dex, species: SpeciesId) -> Option<u16> {
        if !self.of[species.0 as usize].is_empty() {
            return Some(species.0);
        }
        let shown = dex.species(species);
        let alike = |s: SpeciesId| {
            dex.species(s).name.bytes().zip(shown.name.bytes()).take_while(|(x, y)| x == y).count()
        };
        (0..self.of.len() as u16)
            .map(SpeciesId)
            .filter(|&s| !self.of[s.0 as usize].is_empty() && dex.species(s).base_species == shown.base_species)
            .max_by_key(|&s| (alike(s), std::cmp::Reverse(s.0)))
            .map(|s| s.0)
    }

    /// The different kinds of the sets listed under `home`.
    pub fn kinds(&self, home: u16) -> &[Kind] {
        &self.kinds[home as usize]
    }

    pub fn set(&self, k: u32) -> &PokemonSet {
        &self.sets[k as usize]
    }

    /// How well each of `sets`, of one Pokémon, explains what `weights` of
    /// its kinds say.
    pub fn weigh(&self, sets: &[u32], weights: Option<&[f32]>) -> Vec<f32> {
        sets.iter().map(|&k| weights.and_then(|w| w.get(self.kind[k as usize] as usize)).copied().unwrap_or(1.0)).collect()
    }

    /// The sets that fit what `r` shows best: all of it if any set does.
    pub fn fitting(&self, dex: &Dex, r: &MonView) -> Vec<u32> {
        let item = r.own_item.of(r.item);
        let ability = match r.base_ability {
            AbilityState::Known(x) => Some(x),
            AbilityState::Unknown => None,
        };
        let off = |s: &PokemonSet| {
            let moves = r.moves.iter().filter(|x| !s.moves.contains(&x.id)).count();
            6 * moves
                + 3 * usize::from(ability.is_some_and(|x| x != s.ability))
                + 2 * usize::from(item.is_some() && item != s.item)
                + usize::from(r.tera_type.is_some() && r.tera_type != s.tera_type)
        };
        let of = self.of(dex, r.details_species);
        let Some(best) = of.iter().map(|&k| off(&self.sets[k as usize])).min() else { return Vec::new() };
        of.iter().copied().filter(|&k| off(&self.sets[k as usize]) == best).collect()
    }
}

/// A foe's Pokémon that has been on the field.
#[derive(Debug)]
struct Seen {
    row: u8,
    /// Its identity.
    id: u8,
    /// The sets that fit what it has shown, and the running sum of how well
    /// each explains the rest.
    sets: Vec<u32>,
    sums: Vec<f32>,
}

/// What a player knows at a decision, with what follows from it for every
/// guess: made once, sampled many times.
#[derive(Debug)]
pub struct Sampler<'a> {
    format: &'a Format,
    view: PlayerView<'a>,
    ledger: &'a Ledger,
    team: &'a Team,
    pool: &'a SetPool,
    /// The foe's Pokémon seen so far, the one on the field first.
    seen: Vec<Seen>,
}

impl<'a> Sampler<'a> {
    /// For the player of `view`, whose own team is `team`.
    pub fn new(
        format: &'a Format,
        view: PlayerView<'a>,
        ledger: &'a Ledger,
        clues: Option<&Clues>,
        team: &'a Team,
        pool: &'a SetPool,
    ) -> Sampler<'a> {
        let foe = view.me.foe();
        let side = view.foe_side();
        let front = side.slots[0].row;
        let mut rows: Vec<u8> = front.into_iter().collect();
        rows.extend((0..side.mons.len() as u8).filter(|&r| Some(r) != front && side.mons[r as usize].is_revealed()));
        // The label the log's events use for a row (not something a player
        // sees; only matching it to the same Pokémon matters).
        let id = |row: u8| {
            (0..6u8).find(|&id| {
                let who = pikapro::event::Actor { pos: Position::new(foe, 0), species: SpeciesId::default(), active: true, id };
                view.public.row_of_actor(&who) == Some(row)
            })
        };
        let seen = rows
            .into_iter()
            .filter_map(|row| {
                let sets = pool.fitting(format.dex, side.mon(row)?);
                let mut sums = pool.weigh(&sets, clues.and_then(|c| c.weights(row)));
                sums.iter_mut().fold(0.0, |sum, w| {
                    *w += sum;
                    *w
                });
                Some(Seen { row, id: id(row)?, sets, sums })
            })
            .collect();
        Sampler { format, view, ledger, team, pool, seen }
    }

    /// One guess at everything the player can't see.
    pub fn sample(&self, rng: &mut BattleRng) -> Guess {
        let me = self.view.me;
        let mut out = Guess::default();
        out.sides[me.index()].mons = self.own(rng);
        out.sides[me.foe().index()].mons = self.foes(rng);
        if matches!(self.view.own.request, OwnRequest::ForceSwitch { .. }) && !self.ledger.late {
            out.residual = true;
            if let Some(q) = self.unmade_move(&out, rng) {
                out.queued.push(q);
            }
        }
        out
    }

    /// The player's own Pokémon: only dice it never saw are guessed.
    fn own(&self, rng: &mut BattleRng) -> Vec<MonGuess> {
        let (view, side) = (&self.view, self.view.my_side());
        let front = side.active(0).map(|x| x.1);
        view.own
            .mons
            .iter()
            .enumerate()
            .map(|(k, mon)| {
                let row = side.mons.iter().position(|r| r.is_revealed() && r.details_species == mon.species);
                let mut set = self.team.sets[mon.id as usize].clone();
                set.gender = Some(mon.gender);
                let mut g = MonGuess { id: mon.id, row: row.map(|r| r as u8), set, hp: mon.hp, ..MonGuess::default() };
                if let Some(r) = row {
                    self.dice(&mut g, view.me, &side.mons[r], mon.status, mon.ability == a::EARLY_BIRD, k == 0, mon.max_hp, rng);
                }
                if let (0, a::ILLUSION, Some(f)) = (k, mon.base_ability, front)
                    && f.details_species != mon.species
                    && mon.hp > 0
                {
                    g.illusion = view.own.mons.iter().find(|x| x.species == f.details_species).map(|x| x.id);
                }
                g
            })
            .collect()
    }

    /// The foe's: the seen ones with sets that fit, and the rest from the
    /// generator.
    fn foes(&self, rng: &mut BattleRng) -> Vec<MonGuess> {
        let dex = self.format.dex;
        let side = self.view.foe_side();
        let mut out = Vec::with_capacity(6);
        for (k, Seen { row, id, sets, sums }) in self.seen.iter().enumerate() {
            let r = &side.mons[*row as usize];
            let mut set = match sets.len() {
                0 => PokemonSet::new(r.details_species),
                n => {
                    let at = rng.random(1 << 24) as f32 / (1 << 24) as f32 * sums[n - 1];
                    self.pool.sets[sets[sums.partition_point(|&s| s <= at).min(n - 1)] as usize].clone()
                }
            };
            set.level = r.level;
            set.gender = Some(r.gender);
            if let Some(t) = r.tera_type {
                set.tera_type = Some(t);
            }
            self.teach(&mut set, r);
            let status = if k == 0 { side.slots[0].status } else { r.status };
            let max = fresh_pokemon(self.format, &set, *id).max_hp();
            let hp = if r.is_fainted() { 0 } else { hp(if k == 0 { side.slots[0].hp } else { r.hp }, max, rng) };
            let early = set.ability == a::EARLY_BIRD;
            let mut g = MonGuess { id: *id, row: Some(*row), set, hp, ..MonGuess::default() };
            self.dice(&mut g, self.view.me.foe(), r, status, early, k == 0, max, rng);
            out.push(g);
        }
        let mut ids: Vec<u8> = (0..6).filter(|id| out.iter().all(|g| g.id != *id)).collect();
        let base = |s: SpeciesId| dex.species(s).base_species;
        let types = |s: SpeciesId| {
            let t = dex.species(s).types;
            [Some(t.primary), t.secondary]
        };
        ids.reverse();
        let mut tries = 0;
        while let Some(&id) = ids.last() {
            let set = &self.pool.sets[rng.random(self.pool.sets.len() as u32) as usize];
            tries += 1;
            if out.iter().any(|g| base(g.set.species) == base(set.species)) {
                continue;
            }
            // The generator gives a team at most two of a type.
            let full = |t: Type| out.iter().filter(|g| types(g.set.species).contains(&Some(t))).count() >= 2;
            if tries < 200 && types(set.species).into_iter().flatten().any(full) {
                continue;
            }
            ids.pop();
            let hp = fresh_pokemon(self.format, set, id).max_hp();
            out.push(MonGuess { id, set: set.clone(), hp, ..MonGuess::default() });
        }
        out
    }

    /// Puts moves it has shown into a set that lacks them (no set has all
    /// it showed: a disguised Zoroark used one, say).
    fn teach(&self, set: &mut PokemonSet, r: &MonView) {
        for x in r.moves.iter() {
            if set.moves.contains(&x.id) {
                continue;
            }
            if let Some(k) = set.moves.iter().position(|y| r.moves.iter().all(|z| z.id != *y)) {
                *set.moves.iter_mut().nth(k).expect("just found") = x.id;
            } else if set.moves.len() < 4 {
                set.moves.push(x.id);
            }
        }
    }

    /// The counters nobody sees, from their real odds given how long each
    /// has lasted.
    #[allow(clippy::too_many_arguments)]
    fn dice(&self, g: &mut MonGuess, side: SideId, r: &MonView, status: StatusKind, early: bool, front: bool, max: u16, rng: &mut BattleRng) {
        /// A length from `from` to `to`, longer than the `gone` so far.
        fn left(rng: &mut BattleRng, from: u8, to: u8, gone: u8) -> u8 {
            let low = from.max(gone + 1).min(to);
            (rng.random_range(u32::from(low), u32::from(to) + 1) as u8).saturating_sub(gone).max(1)
        }
        if status == StatusKind::Sleep {
            let gone = r.status_turns * (1 + u8::from(early));
            g.sleep = if r.flags.has(MonFlags::SLEEP_FROM_REST) { 3u8.saturating_sub(gone).max(1) } else { left(rng, 2, 4, gone) };
        }
        if !front {
            return;
        }
        let s = self.view.public.side(side);
        let av = &s.slots[0];
        let n = &av.counters;
        if av.volatiles.has(V::CONFUSION) {
            g.confusion = left(rng, 2, 5, n.confusion_checks);
        }
        if av.volatiles.has(V::PARTIALLY_TRAPPED) {
            g.partial_trap = left(rng, 5, 6, n.partial_trap_turns);
        }
        if av.volatiles.has(V::SUBSTITUTE) {
            // (What hits took from it isn't shown.)
            g.substitute = 2 * (max / 4);
        }
        // A rampage shows only by the move: two or three turns.
        let now = !matches!(self.view.own.request, OwnRequest::ForceSwitch { .. }) || self.ledger.late;
        let record = if now { &s.last_turn[0] } else { &s.this_turn[0] };
        let on = record.action == TurnAction::Move
            && !matches!(record.outcome, MoveOutcome::Miss | MoveOutcome::Fail | MoveOutcome::Immune | MoveOutcome::Protected)
            && record.move_id == av.last_move
            && av.last_move.is_some_and(|x| RAMPAGES.contains(&x))
            && !av.volatiles.has(V::CONFUSION);
        if !on {
            return;
        }
        let again = av.volatiles.has(V::LOCKED_MOVE) && n.locked_turns > 0;
        let drawn = if again { 1 } else { rng.random_range(1, 3) as u8 };
        if side == self.view.me
            && now
            && !self.view.own.active[0].is_some_and(|x| matches!(x.moves, OwnMoves::Locked(_)))
        {
            return;
        }
        g.rampage = if now { (1, drawn) } else { (2, drawn + 1) };
    }

    /// The move the foe chose this turn and hasn't made yet: the player's
    /// Pokémon left first. Attacks that looked good against it are likelier.
    fn unmade_move(&self, guess: &Guess, rng: &mut BattleRng) -> Option<QueuedAction> {
        let dex = self.format.dex;
        let (me, foe) = (self.view.me, self.view.me.foe());
        let s = self.view.foe_side();
        let av = &s.slots[0];
        let g = guess.sides[foe.index()].mons.first()?;
        let acted = av.moved_this_turn || self.ledger.past(foe, av.row?).acted_this_turn.is_some();
        if acted || av.turns_active == 0 || g.hp == 0 {
            return None;
        }
        let target = self.view.public.types(me, 0);
        let own = self.view.public.types(foe, 0);
        let bound = av.encore_move.filter(|_| av.volatiles.has(V::ENCORE));
        let bound = bound.or(av.locked_move.filter(|_| av.volatiles.has(V::CHARGING)));
        let bound = bound.or(av.choice_move.filter(|_| {
            g.set.item.is_some_and(|x| [i::CHOICE_BAND, i::CHOICE_SCARF, i::CHOICE_SPECS].contains(&x))
        }));
        let weights: Vec<u32> = g
            .set
            .moves
            .iter()
            .map(|&x| {
                let d = dex.move_(x);
                if bound.is_some_and(|b| b != x && g.set.moves.contains(&b)) || av.disabled_move == Some(x) {
                    return 0;
                }
                if d.category == MoveCategory::Status {
                    return if av.volatiles.has(V::TAUNT) { 0 } else { 40 };
                }
                let stab = own.is_some_and(|t| t.primary == d.ty || t.secondary == Some(d.ty));
                let power = u32::from(d.base_power.max(50)) * if stab { 6 } else { 4 };
                target.map_or(power, |t| d.ty.against_set(t).apply(power)) / 4
            })
            .collect();
        let total: u32 = weights.iter().sum();
        if total == 0 {
            return None;
        }
        let mut at = rng.random(total);
        let slot = weights.iter().position(|&w| {
            let here = at < w;
            at = at.saturating_sub(w);
            here
        })?;
        let move_id = g.set.moves[slot];
        let kind = QueuedKind::Move { slot: slot as u8, move_id, target_loc: 1, gimmick: None };
        Some(QueuedAction { side: foe, id: g.id, kind, fractional_priority: 0 })
    }
}

/// An exact HP that shows as `shown` percent.
fn hp(shown: HpView, max: u16, rng: &mut BattleRng) -> u16 {
    if !shown.is_known() || shown.hp >= shown.max {
        return max;
    }
    let (low, high) = hp_range(shown.hp, max);
    rng.random_range(u32::from(low), u32::from(high) + 1).clamp(1, u32::from(max)) as u16
}
