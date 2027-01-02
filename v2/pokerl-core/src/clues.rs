//! What a foe's hidden item, ability and stats must be for the battle to have
//! gone as it did.
//!
//! The log names an item or an ability only when it does something. A player
//! learns more than that: a hit too hard for anything but a Choice Band, a
//! Pokémon that outran a faster one, a hurt one that Leftovers didn't heal.
//! [`Clues`] keeps, for every foe seen, each combination its sets can have
//! ([`Kind`]) and how well that explains what has happened so far.
//!
//! It is one player's: it reads that player's own team and choices exactly,
//! and of the foe what the log shows ([`Clues::apply`] turns a foe's HP into
//! the percentage the player sees before anything else looks at it).

use pikapro::event::{Actor, BattleEvent, Cause, DamageSource, EffectName, MoveFrom};
use pikapro::rebuild::fresh_pokemon;
use pikapro::state::{SideCondition, Terrain, Weather};
use pikapro::{Format, Mechanics, PokemonSet, SideId, Team};
use pikapro_data::gen9::{abilities as a, items as i, moves as m, species as s};
use pikapro_data::{AbilityId, BoostId, Dex, ItemId, MoveCategory, MoveFlags, MoveId, Type};
use pikapro_protocol::{details_species, hp_shown};
use pikapro_view::{
    AbilityState, ItemState, MonFlags, MonView, OwnItem, OwnOverlay, PublicTracker, PublicVolatiles as V, StatusKind,
    TurnAction,
};

use crate::damage::{ATK, DEF, Fighter, Outcome, SPA, SPD, SPE, Scene, damage};
use crate::encode::usual_stats;
use crate::facts;
use crate::ledger::Ledger;
use crate::worlds::SetPool;

/// What a set hides but its moves and its Tera type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    pub item: Option<ItemId>,
    pub ability: AbilityId,
    /// Maximum HP, then Attack to Speed.
    pub stats: [u16; 6],
}

impl Kind {
    /// The kind of `set`.
    pub fn of(format: &Format, set: &PokemonSet) -> Kind {
        let mon = fresh_pokemon(format, set, 0);
        let n = &mon.stats;
        use pikapro_data::Stat as S;
        let stats = [mon.max_hp(), n[S::Atk], n[S::Def], n[S::SpA], n[S::SpD], n[S::Spe]];
        Kind { item: set.item, ability: set.ability, stats }
    }
}

/// What a kind keeps of its weight when it should have shown itself and
/// didn't: little, but the rules have corners that aren't worked out here.
const SILENT: f32 = 0.01;
/// The chance given to what a kind can't explain, beside what it can.
const SLIP: f32 = 0.004;

/// Abilities that announce themselves when their holder comes in.
const LOUD: [AbilityId; 26] = [
    a::INTIMIDATE,
    a::PRESSURE,
    a::MOLD_BREAKER,
    a::TERAVOLT,
    a::TURBOBLAZE,
    a::UNNERVE,
    a::NEUTRALIZING_GAS,
    a::DOWNLOAD,
    a::AIR_LOCK,
    a::CLOUD_NINE,
    a::AS_ONE_GLASTRIER,
    a::AS_ONE_SPECTRIER,
    a::SWORD_OF_RUIN,
    a::BEADS_OF_RUIN,
    a::TABLETS_OF_RUIN,
    a::VESSEL_OF_RUIN,
    a::DROUGHT,
    a::DRIZZLE,
    a::SAND_STREAM,
    a::SNOW_WARNING,
    a::ELECTRIC_SURGE,
    a::GRASSY_SURGE,
    a::PSYCHIC_SURGE,
    a::MISTY_SURGE,
    a::ORICHALCUM_PULSE,
    a::HADRON_ENGINE,
];
/// Abilities that raise a stat when their holder knocks a Pokémon out.
const PROUD: [AbilityId; 5] = [a::MOXIE, a::BEAST_BOOST, a::CHILLING_NEIGH, a::GRIM_NEIGH, a::SOUL_HEART];
const CHOICE: [ItemId; 3] = [i::CHOICE_BAND, i::CHOICE_SCARF, i::CHOICE_SPECS];

/// One foe's kinds.
#[derive(Clone, Debug, Default, PartialEq)]
struct Row {
    /// The list of them in the [`SetPool`], and how well each explains what
    /// has happened, the best at 1.
    species: u16,
    weight: Vec<f32>,
}

/// A move by one side at the start of a turn, until the other side's shows
/// which was faster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct First {
    move_id: MoveId,
    /// The two Pokémon's public rows, the player's first.
    rows: [u8; 2],
}

/// See the [module](self).
#[derive(Clone, Debug)]
pub struct Clues {
    me: SideId,
    /// The player's own kinds, by identity.
    own: Vec<(pikapro_data::SpeciesId, Kind)>,
    rows: [Option<Row>; 6],
    /// The row that came in last as it was before, for when it turns out to
    /// be a disguise.
    before: Option<(u8, Option<Row>)>,
    /// The move the player has chosen for this turn.
    chosen: Option<MoveId>,
    /// Exact HP of the player's Pokémon on the field.
    hp: u16,
    /// The facts both sides' first moves were made with.
    scene: Option<Duel>,
    first: Option<First>,
    /// Somebody switched or couldn't move this turn: no comparing speeds.
    muddled: bool,
    /// The move being made, its side, and the hits it has landed.
    now: Option<(SideId, MoveId, u8)>,
    crit: bool,
    /// The foe just came in over these hazards (rocks, spikes, toxic spikes,
    /// web), and whether one has worked.
    entry: Option<([bool; 4], bool)>,
    /// The foe's attack hurt: a Life Orb would show next.
    orb: Option<MoveId>,
    /// The player's Pokémon touched the foe: a Rocky Helmet would show next.
    touched: bool,
    /// The foe knocked the player's Pokémon out with a move.
    proud: bool,
    /// The foe's shown HP when Leftovers would have healed it.
    resting: u16,
    /// It couldn't heal at some point of the turn.
    blocked: bool,
    /// Clues read, and those no kind explains.
    pub read: u32,
    pub puzzles: u32,
}

/// Two Pokémon facing each other.
#[derive(Clone, Copy, Debug)]
struct Duel {
    me: Fighter,
    foe: Fighter,
    /// The foe as the log showed it then.
    shown: MonView,
    scene: Scene,
    /// Tailwind on either side.
    tailwind: [bool; 2],
    trick_room: bool,
}

/// What an event says a Pokémon's HP is now.
fn hp_after(event: &BattleEvent) -> Option<(&Actor, u16, u16)> {
    use BattleEvent as E;
    match event {
        E::Switch { actor: t, hp, max_hp, .. }
        | E::Drag { actor: t, hp, max_hp, .. }
        | E::Damage { target: t, hp, max_hp, .. }
        | E::Heal { target: t, hp, max_hp, .. }
        | E::EffectDamage { target: t, hp, max_hp, .. }
        | E::EffectHeal { target: t, hp, max_hp, .. }
        | E::ConditionDamage { target: t, hp, max_hp, .. }
        | E::MoveHeal { target: t, hp, max_hp, .. }
        | E::WishHeal { target: t, hp, max_hp, .. }
        | E::SetHp { target: t, hp, max_hp, .. }
        | E::ManipulationHeal { target: t, hp, max_hp, .. }
        | E::HealSilent { target: t, hp, max_hp, .. }
        | E::HealFromSilent { target: t, hp, max_hp, .. } => Some((t, *hp, *max_hp)),
        _ => None,
    }
}

impl Clues {
    /// `me`'s, with nothing played.
    pub fn new(format: &Format, me: SideId, team: &Team) -> Clues {
        Clues {
            me,
            own: team.sets.iter().map(|s| (details_species(s.species), Kind::of(format, s))).collect(),
            rows: Default::default(),
            before: None,
            chosen: None,
            hp: 0,
            scene: None,
            first: None,
            muddled: false,
            now: None,
            crit: false,
            entry: None,
            orb: None,
            touched: false,
            proud: false,
            resting: 0,
            blocked: false,
            read: 0,
            puzzles: 0,
        }
    }

    /// The player chose `move_id` for this turn (`None`: something else).
    pub fn choose(&mut self, move_id: Option<MoveId>) {
        self.chosen = move_id;
    }

    /// How well each of the [`SetPool::kinds`] of the foe in `row`
    /// explains what has happened; `None` if it says nothing of them.
    pub fn weights(&self, row: u8) -> Option<&[f32]> {
        self.rows.get(row as usize)?.as_ref().map(|r| &r.weight[..])
    }

    /// Reads one event, before `public` and `ledger` do. `own` is the
    /// player's own side as of its last decision.
    pub fn apply(
        &mut self,
        format: &Format,
        pool: &SetPool,
        event: &BattleEvent,
        public: &PublicTracker,
        ledger: &Ledger,
        own: &OwnOverlay,
    ) {
        let (me, foe) = (self.me, self.me.foe());
        let at = Public { format, pool, public, ledger, own };
        // The HP as this player sees it: exact for its own, else a percentage.
        let after = hp_after(event).map(|(t, hp, max)| {
            if t.pos.side == me { (t, hp) } else { (t, u16::from(hp_shown(Mechanics::ScarletViolet, hp, max).0)) }
        });
        self.blocked |= public.side(foe).slots[0].volatiles.has(V::HEAL_BLOCK);
        match event {
            BattleEvent::Turn { .. } => {
                self.settle(&at);
                (self.scene, self.first, self.now) = (None, None, None);
                (self.muddled, self.blocked) = (false, false);
            }
            BattleEvent::Switch { actor, .. } | BattleEvent::Drag { actor, .. } => {
                // (Two that come in together speak up only then.)
                let entry = self.entry.take();
                self.settle(&at);
                self.entry = entry;
                self.muddled = true;
                self.now = None;
                if actor.pos.side == foe {
                    self.arrive(&at, actor, after.map_or(0, |x| x.1), event);
                }
            }
            BattleEvent::Replace { actor, .. } if actor.pos.side == foe => {
                // What the disguise seemed to do was another Pokémon's doing.
                if let Some((row, old)) = self.before.take() {
                    self.rows[row as usize] = old;
                }
                (self.entry, self.orb, self.proud, self.scene, self.first) = (None, None, false, None, None);
                self.muddled = true;
            }
            BattleEvent::Move { user, move_id, from, .. } => {
                self.settle(&at);
                // (Later turns of an Outrage are as good as chosen.)
                let chosen = matches!(from, None | Some(MoveFrom::LockedMove));
                self.moved(&at, user.pos.side, *move_id, chosen);
                self.now = Some((user.pos.side, *move_id, 0));
                self.crit = false;
            }
            BattleEvent::Cant { .. }
            | BattleEvent::StatusCant { .. }
            | BattleEvent::EffectCant { .. }
            | BattleEvent::CantFrom { .. }
            | BattleEvent::CantNoPp { .. } => {
                self.settle(&at);
                self.muddled = true;
                self.now = None;
            }
            BattleEvent::Crit { .. } => self.crit = true,
            BattleEvent::Damage { target, source, .. } => {
                let hp = after.expect("it names the HP").1;
                match source {
                    DamageSource::Move => self.hit(&at, target.pos.side, hp),
                    DamageSource::Confusion => self.muddled = true,
                    DamageSource::Effect(Cause { effect: EffectName::Item(i::LIFE_ORB), .. }) => self.orb = None,
                    DamageSource::Effect(Cause { effect: EffectName::Item(i::ROCKY_HELMET), .. }) => self.touched = false,
                    _ => {}
                }
            }
            BattleEvent::HitCount { target, hits } if target.pos.side == me && self.hp > 0 => {
                // Two to five hits: four or five with Loaded Dice, else
                // seven times in ten two or three.
                if self.now.is_some_and(|x| x.0 == foe && at.dex().move_(x.1).multihit == Some((2, 5))) {
                    self.weigh(&at, false, |k| match k.item {
                        Some(i::LOADED_DICE) => f32::from(u8::from(*hits >= 4)) * 0.5,
                        _ if k.ability == a::SKILL_LINK => f32::from(u8::from(*hits == 5)),
                        _ => [0.35, 0.15][usize::from(*hits >= 4)],
                    });
                }
            }
            BattleEvent::ConditionDamage { target, .. } if target.pos.side == foe => {
                if let Some(e) = &mut self.entry {
                    e.1 = true;
                }
            }
            BattleEvent::StatusStart { target, .. } | BattleEvent::Unboost { target, .. } if target.pos.side == foe => {
                // (Toxic Spikes, Sticky Web: nothing else comes this early.)
                if let Some(e) = &mut self.entry {
                    e.1 = true;
                }
            }
            BattleEvent::Upkeep => {
                self.settle(&at);
                self.rest(&at);
                self.now = None;
            }
            _ => {}
        }
        if let Some((t, hp)) = after {
            if t.pos.side == me {
                self.hp = hp;
            } else if !matches!(event, BattleEvent::Damage { source: DamageSource::Status(_), .. } | BattleEvent::EffectDamage { .. }) {
                // (Poison, burns and Leech Seed come after Leftovers.)
                self.resting = hp;
            }
        }
    }

    /// Weighs the kinds of the foe on the field by how likely each makes what
    /// just happened. Where none explains it, nothing is learnt, and it
    /// counts as a `puzzle`.
    fn weigh(&mut self, at: &Public<'_>, puzzle: bool, chance: impl Fn(&Kind) -> f32) {
        let Some((row, _)) = at.public.side(self.me.foe()).active(0) else { return };
        self.weigh_row(at, row, puzzle, chance);
    }

    fn weigh_row(&mut self, at: &Public<'_>, row: u8, puzzle: bool, chance: impl Fn(&Kind) -> f32) {
        let Some(r) = self.rows.get_mut(row as usize).and_then(|r| r.as_mut()) else { return };
        let kinds = at.pool.kinds(r.species);
        let p: Vec<f32> = kinds.iter().map(chance).collect();
        // Only among the kinds that still count.
        let top = p.iter().zip(&r.weight).filter(|x| *x.1 > 1e-3).map(|x| *x.0).fold(0.0, f32::max);
        self.read += 1;
        if top <= 0.0 {
            self.puzzles += u32::from(puzzle);
            return;
        }
        for (w, p) in r.weight.iter_mut().zip(&p) {
            *w *= p / top + SLIP;
        }
        let best = r.weight.iter().copied().fold(0.0, f32::max).max(1e-30);
        for w in &mut r.weight {
            *w = (*w / best).max(1e-9);
        }
    }

    /// Lowers the kinds that `would` have shown themselves by now.
    fn silent(&mut self, at: &Public<'_>, would: impl Fn(&Kind) -> bool) {
        self.weigh(at, false, |k| if would(k) { SILENT } else { 1.0 });
    }

    /// The foe `actor` comes in with `hp` percent.
    fn arrive(&mut self, at: &Public<'_>, actor: &Actor, hp: u16, event: &BattleEvent) {
        let foe = self.me.foe();
        let side = at.public.side(foe);
        let row = at.public.row_of_actor(actor);
        let (BattleEvent::Switch { status, shown, .. } | BattleEvent::Drag { status, shown, .. }) = event else { return };
        // A new one gets the next row.
        let n = row.map_or(side.mons.len(), |r| r as usize);
        if n >= 6 {
            return;
        }
        self.before = Some((n as u8, self.rows[n].clone()));
        if self.rows[n].is_none() {
            let species = at.pool.home(at.dex(), details_species(shown.unwrap_or(actor.species)));
            if let Some(species) = species {
                self.rows[n] = Some(Row { species, weight: vec![1.0; at.pool.kinds(species).len()] });
            }
        } else if let Some(mon) = row.and_then(|r| side.mon(r)).filter(|m| m.ability == AbilityState::Unknown && !m.is_fainted()) {
            // What happened to it on the bench.
            let was = mon.hp.hp;
            let hurt = was < 100 && was > 0 && mon.hp.is_known();
            if hurt && hp != was {
                self.weigh_row(at, n as u8, false, |k| f32::from(u8::from(k.ability == a::REGENERATOR)));
            } else if hurt {
                self.weigh_row(at, n as u8, false, |k| if k.ability == a::REGENERATOR { SILENT } else { 1.0 });
            }
            if mon.status != StatusKind::None {
                let cured = StatusKind::of(*status) == StatusKind::None;
                self.weigh_row(at, n as u8, false, |k| {
                    if (k.ability == a::NATURAL_CURE) == cured { 1.0 } else { SILENT }
                });
            }
        }
        let layers = |c| side.condition(c).layers > 0;
        let hazards =
            [SideCondition::StealthRock, SideCondition::Spikes, SideCondition::ToxicSpikes, SideCondition::StickyWeb].map(layers);
        self.entry = Some((hazards, false));
    }

    /// What should have shown by now and didn't.
    fn settle(&mut self, at: &Public<'_>) {
        let Some((_, mon)) = at.public.side(self.me.foe()).active(0) else { return };
        let (mon, slot) = (*mon, at.public.side(self.me.foe()).slots[0]);
        let alive = !mon.is_fainted();
        let hidden = mon.item == ItemState::Unknown && mon.own_item == OwnItem::Held;
        let secret = mon.ability == AbilityState::Unknown;
        if let Some((hazards, worked)) = self.entry.take() {
            let f = at.foe(self.me);
            if let Some((f, _)) = f.filter(|_| hazards.contains(&true)) {
                let gravity = at.public.field.gravity.is_some();
                self.weigh(at, true, |k| {
                    let k = at.worn(&mon, k, f);
                    let ground = k.grounded(gravity);
                    let poisoned = hazards[2] && ground && !k.has_type(Type::Poison) && !k.has_type(Type::Steel);
                    let hurts = k.item != Some(i::HEAVY_DUTY_BOOTS)
                        && (k.ability != a::MAGIC_GUARD && (hazards[0] || hazards[1] && ground)
                            || poisoned && f.status == StatusKind::None
                            || hazards[3] && ground && k.ability != a::CLEAR_BODY);
                    if hurts == worked { 1.0 } else { SILENT }
                });
            }
            if alive && secret {
                let field = &at.public.field;
                self.silent(at, |k| {
                    LOUD.contains(&k.ability)
                        && !match k.ability {
                            a::DROUGHT | a::ORICHALCUM_PULSE => field.weather == Some(Weather::Sun),
                            a::DRIZZLE => field.weather == Some(Weather::Rain),
                            a::SAND_STREAM => field.weather == Some(Weather::Sand),
                            a::SNOW_WARNING => field.weather == Some(Weather::Snow),
                            a::ELECTRIC_SURGE | a::HADRON_ENGINE => field.terrain == Some(Terrain::Electric),
                            a::GRASSY_SURGE => field.terrain == Some(Terrain::Grassy),
                            a::PSYCHIC_SURGE => field.terrain == Some(Terrain::Psychic),
                            a::MISTY_SURGE => field.terrain == Some(Terrain::Misty),
                            _ => false,
                        }
                });
            }
            if alive && hidden {
                self.silent(at, |k| {
                    k.item == Some(i::AIR_BALLOON)
                        || k.item == Some(i::BOOSTER_ENERGY) && !slot.volatiles.has(V::PARADOX_BOOST)
                });
            }
        }
        if let Some(id) = self.orb.take()
            && alive
            && hidden
        {
            let forced = !at.dex().move_(id).secondaries.is_empty();
            self.silent(at, |k| {
                k.item == Some(i::LIFE_ORB) && k.ability != a::MAGIC_GUARD && !(k.ability == a::SHEER_FORCE && forced)
            });
        }
        if std::mem::take(&mut self.touched) && hidden {
            self.silent(at, |k| k.item == Some(i::ROCKY_HELMET));
        }
        if std::mem::take(&mut self.proud) && alive && secret {
            self.silent(at, |k| PROUD.contains(&k.ability));
        }
    }

    /// The turn's end, for the foe on the field.
    fn rest(&mut self, at: &Public<'_>) {
        let side = at.public.side(self.me.foe());
        let Some((_, mon)) = side.active(0) else { return };
        let (mon, slot) = (*mon, &side.slots[0]);
        if mon.is_fainted() {
            return;
        }
        if mon.item == ItemState::Unknown && mon.own_item == OwnItem::Held && at.public.field.magic_room.is_none() {
            let hurt = self.resting < 100 && !self.blocked;
            let poison = at.public.types(self.me.foe(), 0).is_some_and(|t| t.primary == Type::Poison || t.secondary == Some(Type::Poison));
            let low = mon.hp.hp;
            let uneasy = at.public.side(self.me).active(0).is_some_and(|(_, m)| {
                matches!(m.ability, AbilityState::Known(a::UNNERVE | a::AS_ONE_GLASTRIER | a::AS_ONE_SPECTRIER))
            });
            self.silent(at, |k| match k.item {
                Some(i::LEFTOVERS) => hurt,
                Some(i::BLACK_SLUDGE) => hurt && poison,
                Some(i::FLAME_ORB | i::TOXIC_ORB) => mon.status == StatusKind::None,
                Some(i::SITRUS_BERRY) => low < 50 && !uneasy,
                Some(i::LUM_BERRY) => mon.status != StatusKind::None && !uneasy,
                Some(i::CHESTO_BERRY) => mon.status == StatusKind::Sleep && !uneasy,
                _ => false,
            });
        }
        if mon.ability == AbilityState::Unknown && slot.turns_active > 0 && slot.boost(BoostId::Spe) < 6 {
            self.silent(at, |k| k.ability == a::SPEED_BOOST);
        }
    }

    /// `side` makes the move `id`, its own choice or one that was `called`.
    fn moved(&mut self, at: &Public<'_>, side: SideId, id: MoveId, chosen: bool) {
        let (me, foe) = (self.me, self.me.foe());
        let dex = at.dex();
        let Some((row, mon)) = at.public.side(foe).active(0) else { return };
        let Some((own_row, _)) = at.public.side(me).active(0) else { return };
        let slot = &at.public.side(foe).slots[0];
        let hidden = mon.item == ItemState::Unknown && mon.own_item == OwnItem::Held;
        if side == foe && chosen && hidden && id != m::STRUGGLE {
            if slot.choice_move.is_some_and(|x| x != id) {
                self.silent(at, |k| k.item.is_some_and(|x| CHOICE.contains(&x)));
            }
            if dex.move_(id).category == MoveCategory::Status {
                self.silent(at, |k| k.item == Some(i::ASSAULT_VEST));
            }
        }
        if self.muddled || !chosen || slot.volatiles.has(V::TRANSFORMED) {
            return;
        }
        let turned = |s: SideId| at.public.side(s).this_turn[0].action == TurnAction::Switch;
        if turned(me) || turned(foe) {
            return;
        }
        // The speeds that decided the turn are those at its first move.
        let Some(first) = self.first else {
            let Some(duel) = at.duel(me, self.hp, &self.own) else { return };
            self.scene = Some(duel);
            self.first = Some(First { move_id: id, rows: [own_row, row] });
            if side == foe
                && let Some(mine) = self.chosen
            {
                self.order(at, mine, id, false);
                self.muddled = true;
            }
            return;
        };
        if side == foe && first.rows == [own_row, row] {
            self.order(at, first.move_id, id, true);
        }
        self.muddled = true;
    }

    /// The player's `mine` came before the foe's `theirs`, or after it.
    fn order(&mut self, at: &Public<'_>, mine: MoveId, theirs: MoveId, before: bool) {
        let Some(d) = self.scene else { return };
        let Some(own) = priority(at.dex(), &d.me, &d.scene, mine) else { return };
        let speed = d.me.speed(&d.scene, d.tailwind[0]);
        self.weigh(at, true, |k| {
            let f = at.worn(&d.shown, k, d.foe);
            let Some(p) = priority(at.dex(), &f, &d.scene, theirs) else { return 0.5 };
            if p != own {
                return f32::from(u8::from((own > p) == before));
            }
            let other = f.speed(&d.scene, d.tailwind[1]);
            if other == speed { 0.5 } else { f32::from(u8::from(((speed > other) != d.trick_room) == before)) }
        });
    }

    /// The move being made hits the Pokémon of `side`, which has `hp` left
    /// (a percentage if it is the foe).
    fn hit(&mut self, at: &Public<'_>, side: SideId, hp: u16) {
        let (me, foe) = (self.me, self.me.foe());
        let crit = std::mem::take(&mut self.crit);
        let Some((by, id, hits)) = &mut self.now else { return };
        // (Future Sight's comes without a move.)
        if *by == side {
            return;
        }
        *hits += 1;
        let (id, n) = (*id, *hits);
        let dex = at.dex();
        let Some((_, mon)) = at.public.side(foe).active(0) else { return };
        let mon = *mon;
        let contact = dex.move_(id).flags.contains(MoveFlags::CONTACT);
        if side == me {
            self.orb = Some(id);
            self.proud |= hp == 0;
        } else {
            self.touched |= contact;
        }
        if matches!(id, m::FICKLE_BEAM | m::COUNTER | m::MIRROR_COAT | m::METAL_BURST | m::COMEUPPANCE) {
            return;
        }
        let Some(d) = at.duel(me, self.hp, &self.own) else { return };
        let scene = Scene { crit, ..d.scene };
        if side == me {
            let was = u32::from(self.hp);
            let dealt = was.saturating_sub(u32::from(hp));
            self.weigh(at, true, |k| {
                let f = at.worn(&mon, k, d.foe);
                match damage(dex, &f, &d.me, &speeds(&scene, &f, &d.me, d.tailwind, true), id, n) {
                    Outcome::NoFormula => 1.0,
                    Outcome::Immune => 0.0,
                    Outcome::Hit(h) => {
                        let fits = |r: u32| if hp == 0 { r >= was } else { r == dealt || hp == 1 && r >= was };
                        (0..16).filter(|&x| fits(h.roll(x))).count() as f32 / 16.0
                    }
                }
            });
        } else {
            let was = mon.hp.hp;
            self.weigh(at, true, |k| {
                let mut f = at.worn(&mon, k, d.foe);
                let max = u32::from(f.max_hp);
                f.hp = ((u32::from(was) * max).div_ceil(100) as u16).clamp(1, f.max_hp);
                match damage(dex, &d.me, &f, &speeds(&scene, &d.me, &f, d.tailwind, false), id, n) {
                    Outcome::NoFormula => 1.0,
                    Outcome::Immune => 0.0,
                    Outcome::Hit(h) => {
                        let (low, high) = hp_range(was, f.max_hp);
                        let (mut fit, mut all) = (0u32, 0u32);
                        for from in (low..=high).step_by(1 + (high - low) as usize / 6) {
                            for x in 0..16 {
                                let left = from.saturating_sub(h.roll(x).min(9999) as u16);
                                let shown = u16::from(hp_shown(Mechanics::ScarletViolet, left, f.max_hp).0);
                                all += 1;
                                fit += u32::from(shown == hp || hp == 1 && left == 0);
                            }
                        }
                        fit as f32 / all.max(1) as f32
                    }
                }
            });
            let hidden = mon.item == ItemState::Unknown && mon.own_item == OwnItem::Held;
            if was == 100 && hp == 0 && n == 1 && hidden {
                self.silent(at, |k| k.item == Some(i::FOCUS_SASH) || k.ability == a::STURDY);
            }
        }
    }
}

/// The exact HPs that show as `shown` percent of `max`.
pub fn hp_range(shown: u16, max: u16) -> (u16, u16) {
    if shown >= 100 {
        return (max, max);
    }
    let (p, max) = (u32::from(shown), u32::from(max));
    // It shows the percentage rounded up, and never 100 when hurt.
    let high = if p >= 99 { max - 1 } else { p * max / 100 };
    let low = (p.saturating_sub(1) * max / 100 + 1).min(high.max(1));
    (low as u16, high.max(low) as u16)
}

/// The scene with the two Speeds in it, the attacker's first.
fn speeds(scene: &Scene, att: &Fighter, def: &Fighter, tailwind: [bool; 2], foe_attacks: bool) -> Scene {
    let [own, foe] = tailwind;
    let (x, y) = if foe_attacks { (foe, own) } else { (own, foe) };
    let mut s = Scene { weather: facts::weather(scene.weather, [att.ability, def.ability]), ..*scene };
    s.speeds = (att.speed(&s, x), def.speed(&s, y));
    s
}

/// The priority of `id` from `f`; `None` where it isn't just a number.
fn priority(dex: &Dex, f: &Fighter, scene: &Scene, id: MoveId) -> Option<i8> {
    let d = dex.move_(id);
    let extra = match f.ability {
        a::PRANKSTER if d.category == MoveCategory::Status => 1,
        a::GALE_WINGS if d.ty == Type::Flying && f.hp >= f.max_hp => 1,
        a::TRIAGE if d.flags.contains(MoveFlags::HEAL) => 3,
        a::MYCELIUM_MIGHT if d.category == MoveCategory::Status => return None,
        a::STALL | a::QUICK_DRAW => return None,
        _ => 0,
    };
    let glide = id == m::GRASSY_GLIDE && scene.terrain == Some(Terrain::Grassy) && f.grounded(scene.gravity);
    Some(d.priority + extra + i8::from(glide))
}

/// What everybody knows, and the tables.
struct Public<'a> {
    format: &'a Format,
    pool: &'a SetPool,
    public: &'a PublicTracker,
    ledger: &'a Ledger,
    own: &'a OwnOverlay,
}

impl Public<'_> {
    fn dex(&self) -> &'static Dex {
        self.format.dex
    }

    /// The Pokémon on the field of `side` as the log shows it, with the
    /// stats most have, and its row.
    fn shown(&self, side: SideId) -> Option<(Fighter, u8, MonView)> {
        let s = self.public.side(side);
        let (row, mon) = s.active(0)?;
        let slot = &s.slots[0];
        let species = slot.transformed.map_or(mon.species, |t| t.species);
        let n = usual_stats(self.dex(), species, mon.level);
        let max = if slot.transformed.is_some() { usual_stats(self.dex(), mon.species, mon.level)[0] } else { n[0] };
        let mut f = Fighter::new(self.dex(), species, mon.level, [n[1], n[2], n[3], n[4], n[5]], max.max(1));
        f.status = slot.status;
        if let Some(t) = self.public.types(side, 0) {
            f.types = [Some(t.primary), t.secondary, slot.added_type];
            f.own_types = f.types;
        }
        if mon.flags.has(MonFlags::TERASTALLIZED) {
            f.tera = mon.tera_type;
            f.types[2] = None;
            let t = self.ledger.past(side, row).types.or(slot.types).unwrap_or(self.dex().species(species).types);
            f.own_types = [Some(t.primary), t.secondary, None];
        }
        let past = self.ledger.past(side, row);
        facts::on_field(&mut f, slot);
        f.face = matches!(mon.species, s::MIMIKYU | s::EISCUE);
        f.fainted = s.fainted;
        f.unburden = past.item_lost;
        f.times_hit = past.times_attacked;
        f.just_in = slot.turns_active == 0;
        f.lowered = past.lowered_this_turn;
        f.hurt = past.hit_this_turn;
        f.last_failed = matches!(s.last_turn[0].outcome, pikapro_view::MoveOutcome::Fail | pikapro_view::MoveOutcome::Miss);
        Some((f, row, *mon))
    }

    /// The foe of `me`, what it hides left open.
    fn foe(&self, me: SideId) -> Option<(Fighter, MonView)> {
        let (mut f, _, mon) = self.shown(me.foe())?;
        f.hp = ((u32::from(mon.hp.hp) * u32::from(f.max_hp)).div_ceil(100) as u16).max(1);
        Some((f, mon))
    }

    /// Both Pokémon on the field, the player's with `hp`.
    fn duel(&self, me: SideId, hp: u16, kinds: &[(pikapro_data::SpeciesId, Kind)]) -> Option<Duel> {
        // A Ditto has the other's stats, and nobody is told of them.
        if SideId::BOTH.iter().any(|&s| self.public.side(s).slots[0].transformed.is_some()) {
            return None;
        }
        let (foe, shown) = self.foe(me)?;
        let (mut own, _, mon) = self.shown(me)?;
        let known = self.own.mons.iter().find(|x| x.species == mon.details_species)?;
        let kind = kinds.iter().find(|x| x.0 == known.species);
        own.max_hp = known.max_hp;
        own.hp = hp.max(1);
        if let Some((_, k)) = kind.filter(|_| mon.species == known.species) {
            own.stats.copy_from_slice(&k.stats[1..]);
        } else if mon.species == known.species {
            own.stats = known.stats;
        }
        own.ability = match mon.ability {
            AbilityState::Known(x) => x,
            AbilityState::Unknown => known.ability,
        };
        own.item = match mon.item {
            ItemState::Known(x) => Some(x),
            ItemState::Unknown => known.item,
            _ => None,
        };
        own.unburden &= own.ability == a::UNBURDEN && own.item.is_none();
        let side = |s: SideId, c| self.public.side(s).condition(c).layers > 0;
        let field = &self.public.field;
        let scene = Scene {
            weather: field.weather,
            terrain: field.terrain,
            gravity: field.gravity.is_some(),
            last_move: self.ledger.last_move,
            ..Scene::default()
        };
        Some(Duel {
            me: own,
            foe,
            shown,
            scene,
            tailwind: [me, me.foe()].map(|s| side(s, SideCondition::Tailwind)),
            trick_room: field.trick_room.is_some(),
        })
    }

    /// `f`, the foe shown as `mon`, if it is a `kind`: what the log has since
    /// shown of it goes first.
    fn worn(&self, mon: &MonView, kind: &Kind, mut f: Fighter) -> Fighter {
        // In another form, it has the stats most have in that one.
        let base = |x| self.dex().species(x).base_stats;
        let home = self.pool.home(self.dex(), mon.details_species).map(pikapro_data::SpeciesId);
        let changed = home.is_none_or(|h| base(h) != base(mon.species)) || mon.flags.has(MonFlags::WAS_DISGUISE);
        let part = u32::from(f.hp) * 1000 / u32::from(f.max_hp).max(1);
        if !changed {
            for (to, from) in [ATK, DEF, SPA, SPD, SPE].into_iter().zip(&kind.stats[1..]) {
                f.stats[to] = *from;
            }
        }
        if !changed {
            f.max_hp = kind.stats[0].max(1);
        }
        f.hp = ((part * u32::from(f.max_hp)).div_ceil(1000) as u16).clamp(1, f.max_hp);
        f.ability = match mon.ability {
            AbilityState::Known(x) => x,
            AbilityState::Unknown => kind.ability,
        };
        f.item = match mon.item {
            ItemState::Known(x) => Some(x),
            ItemState::Unknown => kind.item,
            _ => None,
        };
        f.unburden &= f.ability == a::UNBURDEN && f.item.is_none();
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pikapro::{Battle, BattleOptions, BattleRng, Seed};
    use pikapro_rl::env::shown;
    use pikapro_rl::session::policy_by_name;
    use pikapro_teams::{Mode, TeamGenerator};
    use pikapro_view::{HpReport, OwnTeam, PlayerView, ViewConfig};

    /// `event` with the HP of `foe`'s Pokémon out of 100, as the player sees
    /// it.
    fn as_seen(event: &BattleEvent, foe: SideId) -> BattleEvent {
        use BattleEvent as E;
        let mut e = event.clone();
        match &mut e {
            E::Switch { actor: t, hp, max_hp, .. }
            | E::Drag { actor: t, hp, max_hp, .. }
            | E::Damage { target: t, hp, max_hp, .. }
            | E::Heal { target: t, hp, max_hp, .. }
            | E::EffectDamage { target: t, hp, max_hp, .. }
            | E::EffectHeal { target: t, hp, max_hp, .. }
            | E::ConditionDamage { target: t, hp, max_hp, .. }
            | E::MoveHeal { target: t, hp, max_hp, .. }
            | E::WishHeal { target: t, hp, max_hp, .. }
            | E::SetHp { target: t, hp, max_hp, .. }
            | E::ManipulationHeal { target: t, hp, max_hp, .. }
            | E::HealSilent { target: t, hp, max_hp, .. }
            | E::HealFromSilent { target: t, hp, max_hp, .. }
                if t.pos.side == foe =>
            {
                *hp = u16::from(hp_shown(Mechanics::ScarletViolet, *hp, *max_hp).0);
                *max_hp = 100;
            }
            _ => {}
        }
        e
    }

    /// The same battles read with the foe's exact HP and with what the
    /// player sees of it teach the same. The truth stays likely, too.
    #[test]
    fn clues_read_only_what_is_seen() {
        let format = Format::gen9_random_battle();
        let pool = SetPool::shared();
        let generator = TeamGenerator::new(&format, Mode::Sets).unwrap();
        let policy = policy_by_name("simple_heuristics").unwrap();
        let (mut read, mut puzzles, mut told, mut sure, mut wrong) = (0, 0, 0, 0, 0);
        for seed in 7_600_000..7_600_120u64 {
            let teams = [0, 1].map(|k| generator.team(2 * seed + k).unwrap());
            let mut b = Battle::new(format.clone(), teams.clone(), BattleOptions::new(Seed::fast(seed))).unwrap();
            let fresh = || PublicTracker::new(ViewConfig::new(&format).with_hp(HpReport::Percent));
            // The player's whole reading, from the real log and from its own.
            let mut logs = [0, 1].map(|_| (fresh(), Ledger::new(), Clues::new(&format, SideId::P1, &teams[0])));
            let mut own = [OwnOverlay::default(); 2];
            let mut team = SideId::BOTH.map(|s| OwnTeam::from_team(&teams[s.index()], &format));
            let mut rng = [0, 1].map(|k| BattleRng::new(Seed::fast(2 * seed + k)));
            while b.result().is_none() && b.turn() < 300 {
                let events: Vec<BattleEvent> = b.drain_events().collect();
                for e in &events {
                    for (k, (public, ledger, clues)) in logs.iter_mut().enumerate() {
                        let e = if k == 0 { e.clone() } else { as_seen(e, SideId::P2) };
                        clues.apply(&format, pool, &e, public, ledger, &own[0]);
                        public.apply(&e);
                        ledger.apply(&e, public);
                    }
                    assert_eq!(logs[0].2.rows, logs[1].2.rows, "battle {seed}, after {e:?}");
                }
                for s in SideId::BOTH {
                    own[s.index()] = OwnOverlay::from_battle(&b, s);
                    team[s.index()].observe(&own[s.index()]);
                }
                for s in SideId::BOTH {
                    let k = s.index();
                    if b.legal_actions(s).is_waiting() {
                        continue;
                    }
                    let legal = shown(&b, &own[k], &logs[0].0, s);
                    let c = policy.choose(&PlayerView::new(s, &logs[0].0, &own[k]).with_team(&team[k]), &legal, &mut rng[k]);
                    if b.submit(s, c).is_err() {
                        let c = b.legal_actions(s).sample(&mut rng[k]);
                        b.submit(s, c).unwrap();
                    }
                }
            }
            let (public, _, clues) = &logs[0];
            read += clues.read;
            puzzles += clues.puzzles;
            for (row, mon) in public.side(SideId::P2).mons.iter().enumerate() {
                let (Some(home), Some(w)) = (pool.home(format.dex, mon.details_species), clues.weights(row as u8)) else {
                    continue;
                };
                let Some(set) = teams[1].sets.iter().find(|x| pool.home(format.dex, x.species) == Some(home)) else { continue };
                let truth = Kind::of(&format, set);
                let k = pool.kinds(home).iter().position(|x| *x == truth).expect("the pool has every kind");
                told += 1;
                wrong += u32::from(w[k] < 0.05);
                sure += u32::from(w[k] > 0.99 && w.iter().filter(|x| **x > 0.05).count() * 2 <= w.len());
            }
        }
        println!("{read} clues, {puzzles} unexplained; of {told} foes {sure} narrowed by half or more, {wrong} wrongly");
        assert!(read > 5000 && sure * 5 > told, "the clues taught little: {sure} of {told}");
        assert!(puzzles * 100 < read && wrong * 100 < told, "the clues mislead: {puzzles} of {read}, {wrong} of {told}");
    }
}
