//! What the log said that the public view doesn't keep.
//!
//! pikapro's [`PublicTracker`] holds what a player would note down. A few
//! rules look further back: how often Annihilape was hit, whether Zacian's
//! Intrepid Sword has gone off already. [`Ledger`] reads the same lines and
//! remembers those. It sees only public events, and reads from them only what
//! their log lines show.

use pikapro::event::{AbilityNote, Actor, BattleEvent, CantReason, DamageSource, EffectName, ItemEndNote, LineArg, MoveFrom};
use pikapro::state::SideCondition;
use pikapro::{MAX_TEAM, SideId, Status};
use pikapro_data::{AbilityId, ItemId, MoveId, TypeSet};
use pikapro_data::gen9::{abilities as a, items as i, moves as m};
use pikapro_view::{AbilityState, ItemLoss, ItemState, MonFlags, PublicTracker, PublicVolatiles as V, StatusKind};

/// One Pokémon's history, by its public row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Past {
    /// Hits it took this battle (Rage Fist).
    pub times_attacked: u8,
    /// Intrepid Sword, Dauntless Shield or Supersweet Syrup went off: once a
    /// battle each.
    pub entrance_used: Option<AbilityId>,
    /// Battle Bond went off: once a battle.
    pub bond: bool,
    /// Palafin's arrival in Hero Form was announced.
    pub hero_announced: bool,
    /// Poison Heal, Guts and the like aside: Protean or Libero changed its
    /// type since it came in, which they do once.
    pub protean_used: bool,
    /// Moves and failed attempts since it came in (Fake Out needs none).
    pub actions: u8,
    /// The last move it used since it came in, called ones included.
    pub last_used: Option<MoveId>,
    /// Who was on the other side when it was last damaged by a move this
    /// turn, and after the damage its shown HP.
    pub hit_this_turn: bool,
    /// End-of-turn poison counts since it was badly poisoned or came in
    /// (Poison Heal at full HP shows no line for them).
    pub toxic: u8,
    /// Its badly poisoned status began this turn at the turn's end (Toxic
    /// Orb), after the count.
    pub toxic_fresh: bool,
    /// Its last action was a turn to recharge.
    pub recharged: bool,
    /// Its next attempt to move fails: Truant, every second one.
    pub loafs: bool,
    /// It Terastallized since it came in.
    pub tera_shown: bool,
    /// Its Protosynthesis or Quark Drive came from Booster Energy.
    pub from_booster: bool,
    /// The berry Cud Chew will bring back, and the turn it was eaten in.
    pub cud: Option<(ItemId, u16)>,
    chewing: bool,
    /// What it has used of the moves Transform copied, with the PP spent.
    pub copied: [(MoveId, u8); 4],
    /// It lost its item since it came in (Unburden).
    pub item_lost: bool,
    no_item: bool,
    /// The move it made this turn, if it did.
    pub acted_this_turn: Option<MoveId>,
    /// It ate or used up an item this turn.
    pub used_item: bool,
    /// The item it used up last, for Harvest and Recycle to bring back.
    pub last_item: Option<ItemId>,
    /// The types a move or an ability gave it before it Terastallized.
    pub types: Option<TypeSet>,
    /// The move it announced at the start of the turn (Focus Punch, Beak
    /// Blast), and whether a hit has broken its focus.
    pub charge: Option<(MoveId, bool)>,
    /// The foe's ability took the move it made this turn, or in the turn
    /// before: for the rules the move failed.
    pub absorbed: [bool; 2],
    /// Nothing has happened since that move but what it did (a failed move
    /// shows in the record of the turn).
    pub pivots: bool,
    /// A stat fell this turn.
    pub lowered_this_turn: bool,
    /// A stat rose this turn.
    pub raised_this_turn: bool,
    /// When it came in, in lines of the log's switches: who came in first
    /// decides some ties.
    pub entered: u16,
}

/// See the [module](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    past: [[Past; MAX_TEAM]; 2],
    /// Faints so far, by side: a revived Pokémon still counts (Supreme
    /// Overlord, Last Respects).
    pub fainted: [u8; 2],
    /// A Pokémon of the side fainted this turn, and in the turn before
    /// (Retaliate).
    pub fainted_turns: [[bool; 2]; 2],
    /// Who made the Wish waiting on each side: its row and the turn.
    pub wish: [Option<(u8, u16)>; 2],
    /// Who foresaw an attack on each side: the user's row and the turn.
    pub future: [Option<(u8, u16)>; 2],
    /// The side conditions in the order they went up, by side.
    pub up: [[Option<SideCondition>; 8]; 2],
    /// Who put up each screen, by the side it is on: their side, their row
    /// and the item they showed then.
    pub screens: [[Option<(SideId, u8, ItemState)>; 3]; 2],
    /// The turn's end has passed; only replacements come before the next.
    pub late: bool,
    /// The last move anyone used (Copycat).
    pub last_move: Option<MoveId>,
    /// The Illusion level hint was shown.
    pub illusion_hint: bool,
    entries: u16,
    turn: u16,
}

impl Ledger {
    /// A battle with nothing played.
    pub fn new() -> Ledger {
        Ledger::default()
    }

    /// The history of the Pokémon in `row` of `side`.
    pub fn past(&self, side: SideId, row: u8) -> Past {
        self.past[side.index()].get(row as usize).copied().unwrap_or_default()
    }

    fn of(&mut self, actor: &Actor, public: &PublicTracker) -> Option<&mut Past> {
        let row = public.row_of_actor(actor)?;
        self.past[actor.pos.side.index()].get_mut(row as usize)
    }

    /// Reads one event, after `public` has.
    pub fn apply(&mut self, event: &BattleEvent, public: &PublicTracker) {
        match event {
            BattleEvent::Switch { actor, .. } | BattleEvent::Drag { actor, .. } => {
                self.entries += 1;
                let entered = self.entries;
                let no_item = public.side(actor.pos.side).active(0).is_some_and(|(_, m)| gone(m.item));
                if let Some(p) = self.of(actor, public) {
                    *p = Past {
                        times_attacked: p.times_attacked,
                        entrance_used: p.entrance_used,
                        bond: p.bond,
                        hero_announced: p.hero_announced,
                        last_item: p.last_item,
                        entered,
                        no_item,
                        ..Past::default()
                    };
                }
            }
            BattleEvent::Turn { turn } => {
                self.turn = *turn;
                self.late = false;
                for p in self.past.iter_mut().flatten() {
                    p.acted_this_turn = None;
                    p.pivots = false;
                    p.used_item = false;
                    p.absorbed = [false, p.absorbed[0]];
                    // (What the first ones did on coming in counts for turn 1.)
                    if *turn > 1 {
                        (p.hit_this_turn, p.lowered_this_turn, p.raised_this_turn) = (false, false, false);
                    }
                }
                for f in &mut self.fainted_turns {
                    *f = [false, f[0]];
                }
            }
            BattleEvent::Move { user, move_id, target, from } => {
                let called = matches!(from, Some(MoveFrom::Move(_) | MoveFrom::Ability(_)));
                if *move_id != m::STRUGGLE || from.is_none() {
                    self.last_move = Some(*move_id);
                }
                let turn = self.turn;
                let side = user.pos.side;
                let row = public.row_of_actor(user);
                match *move_id {
                    m::WISH => {
                        if self.wish[side.index()].is_none_or(|(_, t)| t + 1 < turn) {
                            self.wish[side.index()] = row.map(|r| (r, turn));
                        }
                    }
                    m::FUTURE_SIGHT | m::DOOM_DESIRE => {
                        let at = &mut self.future[side.foe().index()];
                        if at.is_none_or(|(_, t)| t + 2 < turn) {
                            *at = row.map(|r| (r, turn));
                        }
                    }
                    _ => {}
                }
                if !called {
                    for p in self.past.iter_mut().flatten() {
                        p.pivots = false;
                    }
                }
                let s = public.side(side);
                let copied = s.slots[0].volatiles.has(V::TRANSFORMED);
                let foe = public.side(side.foe()).active(0);
                let pressed = target.is_some_and(|t| t.pos.side != side)
                    && foe.is_some_and(|(_, m)| m.ability == AbilityState::Known(a::PRESSURE));
                if let Some(p) = self.of(user, public) {
                    if copied
                        && !called
                        && let Some(k) = p.copied.iter_mut().find(|k| k.1 == 0 || k.0 == *move_id)
                    {
                        *k = (*move_id, k.1 + 1 + u8::from(pressed));
                    }
                    p.last_used = Some(*move_id);
                    if !called {
                        p.actions = p.actions.saturating_add(1);
                        p.loafs = true;
                        p.recharged = false;
                        p.acted_this_turn = Some(*move_id);
                        p.pivots = true;
                    }
                }
            }
            BattleEvent::Cant { actor, .. }
            | BattleEvent::StatusCant { actor, .. }
            | BattleEvent::EffectCant { actor, .. }
            | BattleEvent::CantFrom { actor, .. }
            | BattleEvent::CantNoPp { actor, .. } => {
                // Sleep and freeze stop a Pokémon before Truant looks.
                let early =
                    matches!(event, BattleEvent::StatusCant { status: Status::Sleep { .. } | Status::Freeze { .. }, .. });
                let recharge = matches!(event, BattleEvent::Cant { reason: CantReason::Recharge, .. });
                let truant = matches!(event, BattleEvent::CantFrom { effect: EffectName::Ability(a::TRUANT), .. });
                if let Some(p) = self.of(actor, public) {
                    p.actions = p.actions.saturating_add(1);
                    p.recharged = recharge;
                    if !early {
                        // The turn to recharge is the one it loafs in.
                        p.loafs = !truant && !recharge;
                    }
                }
            }
            BattleEvent::Upkeep => {
                self.late = true;
                for p in self.past.iter_mut().flatten() {
                    p.acted_this_turn = None;
                    p.pivots = false;
                    p.charge = None;
                }
                for side in SideId::BOTH {
                    if let Some((row, mon)) = public.side(side).active(0)
                        && mon.status == StatusKind::Toxic
                        && let Some(p) = self.past[side.index()].get_mut(row as usize)
                    {
                        if p.toxic_fresh {
                            p.toxic_fresh = false;
                        } else {
                            p.toxic = (p.toxic + 1).min(15);
                        }
                    }
                }
            }
            BattleEvent::StatusStart { target, .. } => {
                if let Some(p) = self.of(target, public) {
                    (p.toxic, p.toxic_fresh) = (0, false);
                }
            }
            BattleEvent::StatusFrom { target, cause, .. } => {
                let orb = matches!(cause.effect, EffectName::Item(i::TOXIC_ORB));
                if let Some(p) = self.of(target, public) {
                    (p.toxic, p.toxic_fresh) = (0, orb);
                }
            }
            BattleEvent::Damage { target, source, .. } => {
                if let Some(p) = self.of(target, public) {
                    p.hit_this_turn = true;
                    if matches!(source, DamageSource::Move) {
                        p.times_attacked = p.times_attacked.saturating_add(1);
                        if let Some(c) = &mut p.charge {
                            c.1 = true;
                        }
                    }
                }
            }
            BattleEvent::Unboost { target, amount, .. } if *amount > 0 => {
                if let Some(p) = self.of(target, public) {
                    p.lowered_this_turn = true;
                }
            }
            BattleEvent::BoostFrom { target, amount, unboost: true, .. } if *amount > 0 => {
                if let Some(p) = self.of(target, public) {
                    p.lowered_this_turn = true;
                }
            }
            BattleEvent::Boost { target, amount, .. } | BattleEvent::BoostFrom { target, amount, .. }
                if *amount > 0 =>
            {
                if let Some(p) = self.of(target, public) {
                    p.raised_this_turn = true;
                }
            }
            BattleEvent::Faint { actor } => {
                let k = actor.pos.side.index();
                self.fainted[k] = self.fainted[k].saturating_add(1);
                self.fainted_turns[k][0] = true;
            }
            BattleEvent::ChargeStart { actor, move_id } => {
                if let Some(p) = self.of(actor, public) {
                    p.charge = Some((*move_id, false));
                }
            }
            BattleEvent::SideStart { side, condition } => {
                let list = &mut self.up[side.index()];
                if public.side(*side).condition(*condition).layers <= 1 {
                    let mut left = list.iter().flatten().copied().filter(|c| c != condition).collect::<Vec<_>>();
                    left.push(*condition);
                    *list = core::array::from_fn(|k| left.get(k).copied());
                }
                if let Some(k) = SCREENS.iter().position(|c| c == condition) {
                    let s = public.side(*side);
                    self.screens[side.index()][k] = s.screen_setters[k].map(|r| (*side, r, s.screen_setter_items[k]));
                }
            }
            BattleEvent::SwapSideConditions => {
                self.up.swap(0, 1);
                self.screens.swap(0, 1);
            }
            BattleEvent::AbilityShow { actor, ability: a::SAP_SIPPER | a::MOTOR_DRIVE | a::LIGHTNING_ROD | a::STORM_DRAIN | a::WELL_BAKED_BODY | a::WIND_RIDER, note: AbilityNote::Boost, .. }
                if self.of(actor, public).is_some_and(|p| !p.pivots) =>
            {
                for p in self.past[actor.pos.side.foe().index()].iter_mut().filter(|p| p.pivots) {
                    p.absorbed[0] = true;
                }
            }
            BattleEvent::ItemShow { actor, cause: Some(cause), .. } => match cause.effect {
                EffectName::Ability(a::HARVEST) | EffectName::Move(m::RECYCLE) => {
                    if let Some(p) = self.of(actor, public) {
                        p.last_item = None;
                    }
                }
                EffectName::Ability(a::PICKUP) => {
                    let foe = actor.pos.side.foe();
                    if let Some((row, _)) = public.side(foe).active(0) {
                        self.past[foe.index()][row as usize].last_item = None;
                    }
                }
                _ => {}
            },
            BattleEvent::TypeChange { target, types, .. } => {
                let tera = terastallized(target, public);
                if let Some(p) = self.of(target, public) {
                    p.types = Some(*types).filter(|_| !tera).or(p.types);
                }
            }
            BattleEvent::AbilityShow { actor, ability, note: AbilityNote::None | AbilityNote::Boost, .. } => {
                let once = matches!(*ability, a::INTREPID_SWORD | a::DAUNTLESS_SHIELD | a::SUPERSWEET_SYRUP);
                if once && let Some(p) = self.of(actor, public) {
                    p.entrance_used = Some(*ability);
                }
            }
            BattleEvent::ActivateEffect { actor, effect: EffectName::Ability(x), args, .. } => {
                if let Some(p) = self.of(actor, public) {
                    match *x {
                        a::ZERO_TO_HERO => p.hero_announced = true,
                        a::BATTLE_BOND => p.bond = true,
                        a::CUD_CHEW => (p.cud, p.chewing) = (None, true),
                        a::PROTOSYNTHESIS | a::QUARK_DRIVE => {
                            p.from_booster = matches!(args[0], Some(LineArg::Text("[fromitem]")));
                        }
                        _ => {}
                    }
                }
            }
            BattleEvent::Terastallize { actor, .. } => {
                if let Some(p) = self.of(actor, public) {
                    p.tera_shown = true;
                }
            }
            BattleEvent::ItemEnd { actor, item, note, .. } => {
                let turn = self.turn;
                let row = public.row_of_actor(actor);
                let how = row.and_then(|r| public.side(actor.pos.side).mon(r)).map(|m| m.item);
                // (A popped balloon is gone for good.)
                let used = *item != i::AIR_BALLOON
                    && matches!(
                        how,
                        Some(ItemState::Gone { how: ItemLoss::Consumed | ItemLoss::Eaten | ItemLoss::Flung, .. })
                    );
                if let Some(p) = self.of(actor, public) {
                    if *note == ItemEndNote::Eat {
                        if !p.chewing {
                            p.cud = Some((*item, turn));
                        }
                        p.chewing = false;
                    }
                    if used {
                        p.last_item = Some(*item);
                        p.used_item = true;
                    }
                }
            }
            BattleEvent::Transform { actor, target } | BattleEvent::TransformFrom { actor, target, .. } => {
                let hits = self.of(target, public).map_or(0, |p| p.times_attacked);
                if let Some(p) = self.of(actor, public) {
                    p.times_attacked = hits;
                    p.copied = Default::default();
                }
            }
            BattleEvent::TypeChangeFrom { target, types, cause } => {
                let by = matches!(cause.effect, EffectName::Ability(a::PROTEAN | a::LIBERO));
                let tera = terastallized(target, public);
                if let Some(p) = self.of(target, public) {
                    p.protean_used |= by;
                    p.types = Some(*types).filter(|_| !tera).or(p.types);
                }
            }
            BattleEvent::Hint { hint: pikapro::event::Hint::IllusionLevelMod } => self.illusion_hint = true,
            _ => {}
        }
        for side in SideId::BOTH {
            if let Some((row, mon)) = public.side(side).active(0)
                && let Some(p) = self.past[side.index()].get_mut(row as usize)
            {
                let now = gone(mon.item);
                p.item_lost |= now && !p.no_item;
                p.no_item = now;
            }
        }
    }
}

/// The screens, in the order [`Ledger::screens`] has them.
pub const SCREENS: [SideCondition; 3] =
    [SideCondition::Reflect, SideCondition::LightScreen, SideCondition::AuroraVeil];

fn terastallized(actor: &Actor, public: &PublicTracker) -> bool {
    public.side(actor.pos.side).active(0).is_some_and(|(_, m)| m.flags.has(MonFlags::TERASTALLIZED))
}

fn gone(item: ItemState) -> bool {
    matches!(item, ItemState::NoItem | ItemState::Gone { .. })
}
