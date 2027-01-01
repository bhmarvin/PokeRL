//! A battle from a player's view and a guess at the rest.

use pikapro::rebuild::{QueuedAction, QueuedKind, Snapshot, fresh_pokemon, permanent_forme};
use pikapro::state::{
    Boosts, FutureMove, MoveResult, PseudoWeather, SideCondition, SlotCondition, SwitchFlag, Terrain, TransformBase, Volatiles as E,
    Weather, Wish,
};
use pikapro::{
    BattleState, Format, Gimmick, MAX_MOVES, MoveSlot, PokemonState, Position, Request, SideId, Status,
};
use pikapro_data::gen9::{abilities as a, items as i, moves as m, species as sp};
use pikapro_data::{ItemId, MoveId, Stat};
use pikapro_protocol::details_species;
use pikapro_view::{
    AbilityState, ItemLoss, ItemState, MonFlags, MonView, OwnRequest, PlayerView, PublicSide,
    PublicVolatiles as V, StatusKind, TurnAction, TurnRecord,
};

use crate::guess::{Guess, MonGuess, own_id};
use crate::ledger::{Ledger, Past, SCREENS};

/// Something in the view that [`rebuild`] doesn't know how to put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported(pub &'static str);

/// Public volatiles and the engine volatile each one is, where the bit alone
/// settles it. The ones with more to say are handled by name.
const PLAIN: &[(u64, u128)] = &[
    (V::CURSE, E::CURSE),
    (V::TORMENT, E::TORMENT),
    (V::SALT_CURE, E::SALT_CURE),
    (V::IMPRISON, E::IMPRISON),
    (V::NO_RETREAT, E::NO_RETREAT),
    (V::SMACK_DOWN, E::SMACK_DOWN),
    (V::AQUA_RING, E::AQUA_RING),
    (V::INGRAIN, E::INGRAIN),
    (V::CHARGE, E::CHARGE),
    (V::FOCUS_ENERGY, E::FOCUS_ENERGY),
    (V::TAR_SHOT, E::TAR_SHOT),
    (V::POWER_TRICK, E::POWER_TRICK),
    (V::POWER_SHIFT, E::POWER_SHIFT),
    (V::GLAIVE_RUSH, E::GLAIVE_RUSH),
    (V::ABILITY_SUPPRESSED, E::GASTRO_ACID),
    (V::FLASH_FIRE, E::FLASH_FIRE),
    (V::DESTINY_BOND, E::DESTINY_BOND),
    (V::MINIMIZE, E::MINIMIZE),
    (V::DEFENSE_CURL, E::DEFENSE_CURL),
    (V::ROOST, E::ROOST),
];

/// Volatiles no Gen 9 random battle set can cause.
const UNSUPPORTED: &[(u64, &str)] = &[
    (V::MIMIC, "Mimic"),
    (V::UPROAR, "Uproar"),
    (V::LOCK_ON, "Lock-On"),
    (V::COMMANDING, "Commander"),
    (V::DRAGON_CHEER, "Dragon Cheer"),
];

const CHOICE_ITEMS: [ItemId; 3] = [i::CHOICE_BAND, i::CHOICE_SCARF, i::CHOICE_SPECS];

/// The battle `view` shows, with `guess` for what it doesn't, ready for
/// [`pikapro::Battle::from_snapshot`].
pub fn rebuild(format: &Format, view: &PlayerView<'_>, ledger: &Ledger, guess: &Guess) -> Result<Snapshot, Unsupported> {
    let mut state = BattleState::default();
    let public = view.public;
    state.turn = public.turn;
    let between = matches!(view.own.request, OwnRequest::Move);

    for side in SideId::BOTH {
        bench(format, view, ledger, guess, side, &mut state)?;
    }
    for side in SideId::BOTH {
        transform(format, view, ledger, guess, side, &mut state);
    }
    for side in SideId::BOTH {
        active(view, ledger, guess, side, between, &mut state)?;
        side_state(view, ledger, guess, side, &mut state);
    }
    for side in SideId::BOTH {
        // The turn's end showed the real types of a Pokémon behind Illusion,
        // and the engine keeps that with the disguise.
        let as_id = guess.sides[side.index()].mons.first().and_then(|m| m.illusion);
        if let Some(at) = as_id.and_then(|id| state.side(side).position_of(id)) {
            state.side_mut(side).team[at].illusion_apparent = public.side(side).slots[0].types;
        }
    }
    field(view, guess, &mut state);
    state.field.illusion_level_hint = ledger.illusion_hint;

    let requests =
        if between { [Request::Move; 2] } else { flags(format, view, ledger, guess, &mut state) };
    Ok(Snapshot {
        state,
        requests,
        mid_turn: !between,
        queued: guess.queued,
        residual: guess.residual,
        last_move: ledger.last_move,
        effect_order: 1000,
        settle: between,
    })
}

/// Who must switch in the middle of a turn, and why: the flags that say so.
fn flags(format: &Format, view: &PlayerView<'_>, ledger: &Ledger, guess: &Guess, state: &mut BattleState) -> [Request; 2] {
    let pivots = SideId::BOTH.map(|side| {
        let g = guess.sides[side.index()].mons.first();
        let past = g.map_or_else(Past::default, |g| past_of(ledger, view.public.side(side), side, true, g));
        let team = &state.side(side).team;
        // Revival Blessing asks for a fainted one.
        let revives = past.acted_this_turn == Some(m::REVIVAL_BLESSING);
        let can = !team[0].is_fainted() && team.iter().skip(1).any(|m| m.is_fainted() == revives);
        // A player who must replace a fainted Pokémon would be waiting if
        // the foe had a switch to make first.
        let mine = matches!(view.own.request, OwnRequest::ForceSwitch { .. });
        let forced = if side == view.me { mine } else { !(mine && state.side(view.me).team[0].is_fainted()) };
        past.acted_this_turn
            .filter(|&x| can && forced && past.pivots && format.dex.move_(x).self_switch.is_some())
    });
    SideId::BOTH.map(|side| {
        let side_state = state.side_mut(side);
        let bench = side_state.team.iter().skip(1).any(|m| !m.is_fainted());
        if pivots[side.foe().index()].is_some() {
            // The other side's switch comes first; a fainted Pokémon has
            // left the field and its replacement is asked for later.
            if side_state.team[0].is_fainted() {
                side_state.active[0] = None;
            }
            return Request::Wait;
        }
        let Some(mon) = side_state.active_mut(0) else { return Request::Wait };
        let asked = side == view.me && matches!(view.own.request, OwnRequest::ForceSwitch { .. });
        if let Some(x) = pivots[side.index()] {
            mon.switch_flag = SwitchFlag::Move(x);
            mon.skip_before_switch_out = x != m::REVIVAL_BLESSING;
            if x == m::REVIVAL_BLESSING {
                side_state.conditions.slots[0].order.push(SlotCondition::RevivalBlessing);
            }
        } else if mon.is_fainted() && bench {
            mon.switch_flag = SwitchFlag::Fainted;
            side_state.active[0] = None;
        } else if asked {
            mon.switch_flag = SwitchFlag::True;
        } else {
            return Request::Wait;
        }
        Request::ForceSwitch { slots: [true, false] }
    })
}

/// The public record of a Pokémon, and the slot it is on the field in. Under
/// Illusion the record on the field is the disguise's: the disguise's own is
/// as it was before, and the Pokémon behind has only its own past.
fn record<'a>(s: &'a PublicSide, side: &crate::SideGuess, g: &MonGuess) -> (Option<&'a MonView>, bool) {
    let shown = s.active(0).map(|(row, _)| row);
    // (Zoroark keeps its disguise on the bench, where it means nothing.)
    let front = side.mons.first();
    let disguised = front.and_then(|m| m.illusion);
    if g.illusion.is_some() && front.is_some_and(|m| m.id == g.id) {
        return (g.row.and_then(|r| s.mon(r)), true);
    }
    if disguised == Some(g.id) {
        let before = &s.entered[0];
        return ((before.level > 0).then_some(before), false);
    }
    let on = g.row.is_some() && g.row == shown;
    (g.row.and_then(|r| s.mon(r)), on)
}

/// Every Pokémon as if it stood on the bench: what switching out keeps.
fn bench(
    format: &Format,
    view: &PlayerView<'_>,
    ledger: &Ledger,
    guess: &Guess,
    side: SideId,
    state: &mut BattleState,
) -> Result<(), Unsupported> {
    let s = view.public.side(side);
    let sg = &guess.sides[side.index()];
    for g in sg.mons.iter() {
        let mut mon = fresh_pokemon(format, &g.set, g.id);
        let (rec, on) = record(s, sg, g);
        let own = own_id(view, side, g.id).map(|k| &view.own.mons[k]);
        if let Some(r) = rec {
            let changed_in = on && s.entered[0].details_species != r.details_species;
            forme(format, &mut mon, r, changed_in);
            for used in r.moves.iter() {
                if let Some(slot) = mon.moves.iter_mut().find(|x| x.id == used.id) {
                    slot.pp = slot.max_pp.saturating_sub(used.pp_spent);
                }
            }
            match r.item {
                ItemState::Known(item) => mon.item = Some(item),
                ItemState::NoItem => mon.item = None,
                ItemState::Gone { how, .. } => {
                    mon.item = None;
                    mon.ate_berry = how == ItemLoss::Eaten;
                }
                ItemState::Unknown => {}
            }
            if let AbilityState::Known(x) = r.base_ability {
                mon.base_ability = x;
                mon.ability = x;
            }
            if let Some(t) = r.tera_type {
                mon.tera_type = t;
            }
        }
        // Under Illusion the log says that the disguise Terastallized.
        let tera = match own {
            Some(o) => o.terastallized.is_some(),
            None if on && g.illusion.is_some() => past_of(ledger, s, side, true, g).tera_shown,
            None => rec.is_some_and(|r| r.flags.has(MonFlags::TERASTALLIZED)),
        };
        if tera {
            mon.terastallized = true;
            mon.types = mon.tera_types().unwrap_or(mon.base_types);
        }
        let past = past_of(ledger, s, side, sg.mons[0].id == g.id, g);
        mon.record.times_attacked = past.times_attacked;
        mon.last_item = past.last_item;
        mon.sword_boost = past.entrance_used == Some(a::INTREPID_SWORD);
        mon.shield_boost = past.entrance_used == Some(a::DAUNTLESS_SHIELD);
        mon.syrup_triggered = past.entrance_used == Some(a::SUPERSWEET_SYRUP);
        mon.bond_triggered = past.bond;
        mon.hero_message_displayed = past.hero_announced;
        mon.sleep_source_ally = rec.is_some_and(|r| r.flags.has(MonFlags::SLEEP_FROM_REST));
        mon.illusion = g.illusion;
        let status = if let Some(o) = own {
            o.status
        } else if on {
            s.slots[0].status
        } else {
            rec.map_or(StatusKind::None, |r| r.status)
        };
        let turns = rec.map_or(0, |r| r.status_turns);
        mon.status = match status {
            StatusKind::None => Status::None,
            StatusKind::Burn => Status::Burn,
            StatusKind::Freeze => Status::Freeze { turns: 0 },
            StatusKind::Paralysis => Status::Paralysis,
            StatusKind::Poison => Status::Poison,
            StatusKind::Toxic => Status::Toxic { counter: turns.max(past.toxic) },
            StatusKind::Sleep => Status::Sleep { turns: g.sleep },
        };
        mon.hp = g.hp;
        // A player knows its own HP, PP, item and ability.
        if let Some(o) = own {
            mon.hp = o.hp;
            mon.item = o.item;
            mon.ability = o.ability;
            mon.base_ability = o.base_ability;
            if let Some(t) = view.team.and_then(|t| t.get(g.id)) {
                // The last request with the Pokémon in it doesn't count what
                // it used then; the log does.
                for (slot, k) in mon.moves.iter_mut().zip(0..MAX_MOVES) {
                    slot.pp = slot.pp.min(t.pp[k]);
                }
            }
        }
        if mon.hp == 0 {
            mon.status = Status::None;
        }
        state.side_mut(side).team.push(mon);
    }
    let any = s.active(0).is_some();
    state.side_mut(side).active = [any.then_some(0), None];
    Ok(())
}

/// What the log said about a Pokémon: under Illusion, its disguise's row is
/// where the lines since it came in went.
fn past_of(ledger: &Ledger, s: &PublicSide, side: SideId, front: bool, g: &MonGuess) -> Past {
    let row = if g.illusion.is_some() && front { s.slots[0].row } else { g.row };
    row.map_or_else(Past::default, |r| ledger.past(side, r))
}

/// The forme the record shows.
fn forme(format: &Format, mon: &mut PokemonState, r: &MonView, changed_in: bool) {
    if r.details_species != details_species(mon.base_species) {
        permanent_forme(format.dex, mon, r.details_species);
        mon.volatile_counters.types = None;
        // A Tera forme goes back when it faints.
        let of = format.dex.species(r.details_species).base_species;
        if r.flags.has(MonFlags::TERASTALLIZED) && [sp::OGERPON, sp::TERAPAGOS, sp::MORPEKO].contains(&of) {
            mon.forme_regression = Some(mon.set_species);
        }
    }
    if changed_in && r.details_species != details_species(mon.set_species) {
        // It busted (or went Tera) since it came in.
        mon.volatile_counters.types = Some(mon.base_types);
        mon.volatile_counters.ability_state.busted = true;
    }
    if r.species != r.details_species {
        mon.change_species(format.dex, r.species);
    }
}

/// Transform's copy, from the other side as [`bench`] made it.
fn transform(format: &Format, view: &PlayerView<'_>, ledger: &Ledger, guess: &Guess, side: SideId, state: &mut BattleState) {
    let av = &view.public.side(side).slots[0];
    let Some(t) = av.transformed else { return };
    let Some(target) = guess.of_row(t.side, t.row) else { return };
    let Some(pos) = state.side(t.side).position_of(target.id) else { return };
    let mut of = state.side(t.side).team[pos];
    if details_species(of.species) != t.species {
        of.change_species(format.dex, t.species);
    }
    let Some(mon) = state.side_mut(side).active_mut(0) else { return };
    mon.volatile_counters.transform = Some(TransformBase {
        species: of.species,
        own_species: mon.species,
        moves: mon.moves,
        stats: mon.stats,
        types: mon.types,
        base_types: mon.base_types,
    });
    let hp = mon.stats[Stat::Hp];
    mon.stats = of.stats;
    mon.stats[Stat::Hp] = hp;
    let types = av.types.unwrap_or(of.base_types);
    mon.base_types = types;
    mon.volatile_counters.types = Some(types);
    if !mon.terastallized {
        mon.types = types;
    }
    mon.volatile_counters.type_unknown = !mon.terastallized && t.side != side;
    mon.ability = of.ability;
    mon.moves.clear();
    let front = guess.sides[side.index()].mons.first();
    let past = front.map_or_else(Past::default, |g| past_of(ledger, view.public.side(side), side, true, g));
    for slot in of.moves.iter() {
        let max = format.dex.move_(slot.id).pp.min(5);
        let used = past.copied.iter().find(|k| k.0 == slot.id).map_or(0, |k| k.1);
        mon.moves.push(MoveSlot {
            id: slot.id,
            pp: max.saturating_sub(used),
            max_pp: max,
            disabled: false,
            target: slot.target,
        });
    }
    mon.volatiles.set(E::TRANSFORMED);
}

fn active(
    view: &PlayerView<'_>,
    ledger: &Ledger,
    guess: &Guess,
    side: SideId,
    between: bool,
    state: &mut BattleState,
) -> Result<(), Unsupported> {
    let s = view.public.side(side);
    let Some((_, row)) = s.active(0) else { return Ok(()) };
    let av = &s.slots[0];
    let g = &guess.sides[side.index()].mons[0];
    let foe_side = view.public.side(side.foe());
    let source = |x: Option<(SideId, u8)>| {
        // A slot's Pokémon as the engine names it: its side and id.
        x.map(|(by, _)| (by, guess.sides[by.index()].mons[0].id))
    };
    let Some(mon) = state.side_mut(side).active_mut(0) else { return Ok(()) };
    if mon.is_fainted() {
        return Ok(());
    }
    for &(bit, name) in UNSUPPORTED {
        if av.volatiles.has(bit) {
            return Err(Unsupported(name));
        }
    }
    let b = av.boosts;
    mon.boosts = Boosts { atk: b[0], def: b[1], spa: b[2], spd: b[3], spe: b[4], accuracy: b[5], evasion: b[6] };
    mon.illusion = g.illusion;
    if let AbilityState::Known(x) = row.ability
        && g.illusion.is_none()
    {
        mon.ability = x;
    }
    if let Some(o) = own_id(view, side, g.id).map(|k| &view.own.mons[k]) {
        mon.ability = o.ability;
    }
    if let Some(t) = av.types
        && g.illusion.is_none()
        && av.transformed.is_none()
        && !mon.terastallized
    {
        mon.types = t;
        if av.volatiles.has(V::TYPE_CHANGE) {
            mon.volatile_counters.types = Some(t);
        }
    }
    mon.volatile_counters.added_type = av.added_type;
    mon.active_turns = u16::from(av.turns_active);
    mon.last_move = av.last_move;
    mon.protect_counter = av.counters.protect_chain;

    let past = past_of(ledger, s, side, true, g);
    mon.active_move_actions = past.actions;
    if mon.terastallized && mon.volatile_counters.transform.is_none() && past.types.is_some() {
        // (Its own types still count for its moves' power.)
        mon.volatile_counters.types = past.types;
    }
    let c = &mut mon.volatile_counters;
    c.settled = av.turns_active > 0;
    c.hurt_this_turn = past.hit_this_turn;
    c.stats_lowered_this_turn = past.lowered_this_turn;
    c.stats_raised_this_turn = past.raised_this_turn;
    c.tera_apparent = mon.terastallized && past.tera_shown;
    c.ability_state.seek = mon.ability == a::TRACE;
    c.ability_state.unnerved = [a::UNNERVE, a::AS_ONE_GLASTRIER, a::AS_ONE_SPECTRIER].contains(&mon.ability);
    c.ability_order = 2 * past.entered;
    c.item_order = if mon.item.is_some() { 2 * past.entered + 1 } else { 0 };
    c.ability_state.type_changed = past.protean_used;
    c.ability_state.fallen = av.counters.fallen;
    if av.volatiles.has(V::SLOW_START) {
        c.ability_state.slow_start = 5u8.saturating_sub(av.counters.slow_start_turns);
    }

    let has = |bit| av.volatiles.has(bit);
    for &(bit, flag) in PLAIN {
        if has(bit) {
            mon.volatiles.set(flag);
        }
    }
    if past.loafs && mon.ability == a::TRUANT {
        mon.volatiles.set(E::TRUANT);
    }
    if past.item_lost && mon.ability == a::UNBURDEN {
        mon.volatiles.set(E::UNBURDEN);
    }
    let n = &av.counters;
    let c = &mut mon.volatile_counters;
    let v = &mut mon.volatiles;
    if n.protect_chain > 0 {
        v.set(E::STALL);
        mon.stall_turns = 1;
        if let Some(x) = past.acted_this_turn.and_then(guard).filter(|_| !between) {
            mon.stall_turns = 2;
            v.set(x);
        }
    }
    if has(V::SUBSTITUTE) {
        v.set(E::SUBSTITUTE);
        c.substitute_hp_halves = g.substitute;
    }
    if has(V::CONFUSION) {
        v.set(E::CONFUSION);
        c.confusion = g.confusion;
    }
    if has(V::TAUNT) {
        v.set(E::TAUNT);
        c.taunt = (3 + u8::from(n.taunt_long)).saturating_sub(n.taunt_turns);
    }
    if has(V::ENCORE) {
        v.set(E::ENCORE);
        c.encore = (3 + u8::from(n.encore_long)).saturating_sub(n.encore_turns);
        c.encore_move = av.encore_move.unwrap_or_default();
    }
    if has(V::DISABLE) {
        v.set(E::DISABLE);
        c.disable = (5 - u8::from(n.disable_short)).saturating_sub(n.disable_turns);
        c.disable_move = av.disabled_move.unwrap_or_default();
    }
    if has(V::LEECH_SEED) {
        v.set(E::LEECH_SEED);
        c.leech_seed_slot = av.leech_seed_slot.map_or(Position::new(side.foe(), 0), |(s, k)| Position::new(s, k));
    }
    if has(V::YAWN) {
        v.set(E::YAWN);
        c.yawn = 2u8.saturating_sub(n.yawn_turns);
        c.yawn_source = Position::new(side.foe(), 0);
    }
    if has(V::PERISH_SONG) {
        v.set(E::PERISH_SONG);
        c.perish_song = n.perish;
    }
    if has(V::ATTRACT) {
        v.set(E::ATTRACT);
        c.attract_by = source(Some((side.foe(), 0))).unwrap_or_default();
    }
    if has(V::SYRUP_BOMB) {
        v.set(E::SYRUP_BOMB);
        c.syrup_bomb = 4u8.saturating_sub(n.syrup_bomb_turns);
        c.syrup_bomb_by = source(Some((side.foe(), 0))).unwrap_or_default();
    }
    if has(V::THROAT_CHOP) {
        v.set(E::THROAT_CHOP);
        c.throat_chop = 2u8.saturating_sub(n.throat_chop_turns);
    }
    if has(V::HEAL_BLOCK) {
        v.set(E::HEAL_BLOCK);
        c.heal_block = 2u8.saturating_sub(n.heal_block_turns);
    }
    if has(V::MAGNET_RISE) {
        v.set(E::MAGNET_RISE);
        c.magnet_rise = 5u8.saturating_sub(n.magnet_rise_turns);
    }
    if has(V::TRAPPED) {
        if av.octolocked {
            v.set(E::OCTOLOCK);
            c.octolock_by = source(Some((side.foe(), 0))).unwrap_or_default();
        } else {
            v.set(E::TRAPPED);
            c.trapped_by = source(av.trapped_by).unwrap_or_default();
        }
    }
    if let Some((by, r, mv)) = av.partial_trap.filter(|_| has(V::PARTIALLY_TRAPPED)) {
        v.set(E::PARTIALLY_TRAPPED);
        c.partially_trapped = g.partial_trap;
        c.partially_trapped_move = mv;
        let by_id = guess.of_row(by, r).map_or(0, |x| x.id);
        c.partially_trapped_by = (by, by_id);
        let item = foe_side.mon(r).map_or(ItemState::Unknown, |x| x.item);
        let held = match item {
            ItemState::Known(x) => Some(x),
            ItemState::Unknown => guess.of_row(by, r).and_then(|x| x.set.item),
            _ => None,
        };
        c.bound_divisor = if held == Some(i::BINDING_BAND) { 6 } else { 8 };
    }
    if has(V::STOCKPILE) {
        v.set(E::STOCKPILE);
        c.stockpile_layers = n.stockpile;
    }
    if has(V::MUST_RECHARGE) {
        v.set(E::MUST_RECHARGE);
        c.must_recharge = 1;
    }
    if has(V::CHARGING) {
        v.set(E::TWO_TURN_MOVE);
        v.set(E::CHARGING);
        // (It began this turn, and the turn isn't over.)
        let new = !between && past.acted_this_turn.is_some();
        c.two_turn = 1 + u8::from(new);
        c.charging = u8::from(!new);
        c.charge_move = av.locked_move.unwrap_or_default();
        c.charge_target_loc = 1;
    }
    if g.rampage.1 > 0 {
        v.set(E::LOCKED_MOVE);
        (c.locked_move, c.locked_true_duration) = g.rampage;
        c.locked_move_id = av.last_move.unwrap_or_default();
    }
    if has(V::PARADOX_BOOST) {
        let quark = mon.ability == a::QUARK_DRIVE;
        v.set(if quark { E::QUARK_DRIVE } else { E::PROTOSYNTHESIS });
        c.paradox_stat = av.boosted_stat.map_or(0, |b| b as u8);
    }
    c.paradox_booster = past.from_booster && has(V::PARADOX_BOOST);
    c.item_state.booster_started = mon.item == Some(i::BOOSTER_ENERGY);
    if let Some((berry, turn)) = past.cud
        && mon.ability == a::CUD_CHEW
    {
        let over = u8::from(between || ledger.late || turn < view.public.turn);
        c.ability_state.cud_chew_berry = Some(berry);
        c.ability_state.cud_chew_counter = 2 - over;
    }
    if let Some(mv) = av.choice_move
        && !av.item_received
        && mon.item.is_some_and(|x| CHOICE_ITEMS.contains(&x))
    {
        v.set(E::CHOICE_LOCK);
        c.choice_lock = mv;
    }
    // (Chilly Reception gets ready without a word.)
    let charged = |q: &&QueuedAction| !matches!(q.kind, QueuedKind::PriorityCharge { .. });
    let chilly = guess.queued.iter().all(|q| charged(&q)) && guess.queued.iter().any(|q| {
        q.side == side && matches!(q.kind, QueuedKind::Move { move_id: m::CHILLY_RECEPTION, .. })
    });
    if let Some((x, broken)) = past.charge.or(chilly.then_some((m::CHILLY_RECEPTION, false))) {
        v.set(E::PRIORITY_CHARGE);
        c.priority_charge = x;
        c.lost_focus = broken && x == m::FOCUS_PUNCH;
    }
    let how = |t, absorbed| if absorbed { MoveResult::Failed } else { result(t) };
    c.move_last_turn = if past.recharged { MoveResult::Null } else { how(&s.last_turn[0], past.absorbed[1]) };
    if !between {
        c.move_this_turn = how(&s.this_turn[0], past.absorbed[0]);
    }
    if has(V::CHARGING) {
        let at = if c.two_turn == 2 { &mut c.move_this_turn } else { &mut c.move_last_turn };
        *at = MoveResult::Null;
    }
    mon.used_item_this_turn = past.used_item && !between;
    Ok(())
}

/// How a turn of the slot went, as far as Stomping Tantrum cares.
fn result(t: &TurnRecord) -> MoveResult {
    use pikapro_view::MoveOutcome as O;
    match (t.action, t.outcome) {
        (TurnAction::Move, O::Miss | O::Fail | O::Immune) => MoveResult::Failed,
        // (Stopped by nothing but a protection.)
        (TurnAction::Move, O::Protected) => MoveResult::Null,
        (TurnAction::Move, _) => MoveResult::Succeeded,
        (TurnAction::Cant, _) => MoveResult::Failed,
        _ => MoveResult::Undefined,
    }
}

/// The volatile of a move that guards for the rest of the turn.
fn guard(move_id: MoveId) -> Option<u128> {
    Some(match move_id {
        m::BANEFUL_BUNKER => E::BANEFUL_BUNKER,
        m::BURNING_BULWARK => E::BURNING_BULWARK,
        m::KINGS_SHIELD => E::KINGS_SHIELD,
        m::OBSTRUCT => E::OBSTRUCT,
        m::SILK_TRAP => E::SILK_TRAP,
        m::SPIKY_SHIELD => E::SPIKY_SHIELD,
        m::ENDURE => E::ENDURE,
        m::PROTECT | m::DETECT => E::PROTECT,
        _ => return None,
    })
}

fn side_state(view: &PlayerView<'_>, ledger: &Ledger, guess: &Guess, side: SideId, state: &mut BattleState) {
    let s = view.public.side(side);
    let turn = state.turn;
    let out = state.side_mut(side);
    if s.tera_used {
        out.gimmicks_used.insert(Gimmick::Terastallize);
    }
    out.total_fainted = ledger.fainted[side.index()];
    [out.fainted_this_turn, out.fainted_last_turn] = ledger.fainted_turns[side.index()];
    let mut up: Vec<(usize, SideCondition)> = Vec::new();
    for c in SideCondition::ALL {
        let x = s.condition(c);
        if x.layers == 0 {
            continue;
        }
        let turns = match c {
            _ if c.is_hazard() => x.layers,
            _ if SCREENS.contains(&c) => {
                let k = SCREENS.iter().position(|x| *x == c).unwrap_or(0);
                let clay = ledger.screens[side.index()][k].is_some_and(|(by, row, shown)| {
                    let who = guess.sides[by.index()].mons.iter().find(|x| x.row == Some(row));
                    held_then(shown, who) == Some(i::LIGHT_CLAY)
                }) || x.turns >= 5;
                (if clay { 8u8 } else { 5 }).saturating_sub(x.turns)
            }
            SideCondition::Tailwind | SideCondition::FirePledge | SideCondition::GrassPledge
            | SideCondition::WaterPledge => 4u8.saturating_sub(x.turns),
            SideCondition::WideGuard | SideCondition::QuickGuard => 1,
            _ => 5u8.saturating_sub(x.turns),
        };
        *out.conditions.turns_mut(c) = turns;
        let order = ledger.up[side.index()].iter().position(|x| *x == Some(c));
        up.push((order.unwrap_or(usize::MAX), c));
    }
    up.sort_by_key(|x| x.0);
    for (_, c) in up {
        out.conditions.order.push(c);
    }
    let f = s.future[0];
    if let Some(move_id) = f.move_id {
        let (row, used) = ledger.future[side.index()].unwrap_or((0, turn.saturating_sub(u16::from(f.turns))));
        out.future_moves[0] = Some(FutureMove {
            move_id,
            source_side: side.foe(),
            source_id: guess.of_row(side.foe(), row).map_or(0, |x| x.id),
            ending_turn: used + 1,
        });
        out.conditions.slots[0].order.push(SlotCondition::FutureMove);
    }
    let w = s.slot_conditions[0];
    if let Some(turns) = w.wish {
        let (row, made) = ledger.wish[side.index()].unwrap_or((0, turn.saturating_sub(u16::from(turns))));
        let by = guess.of_row(side, row).map_or(0, |x| x.id);
        let at = out.position_of(by).unwrap_or(0);
        out.conditions.slots[0].order.push(SlotCondition::Wish);
        out.conditions.slots[0].wish = Wish {
            starting_turn: made.saturating_sub(1) % 256,
            hp: (out.team[at].max_hp() / 2).max(1),
            wisher: out.team[at].species,
            wisher_id: by,
        };
    }
    if w.healing_wish {
        out.conditions.slots[0].order.push(SlotCondition::HealingWish);
    }
    if w.lunar_dance {
        out.conditions.slots[0].order.push(SlotCondition::LunarDance);
    }
}

/// The item a Pokémon held when it set something up.
fn held_then(shown: ItemState, who: Option<&MonGuess>) -> Option<ItemId> {
    match shown {
        ItemState::Known(x) => Some(x),
        ItemState::Unknown => who.and_then(|g| g.set.item),
        _ => None,
    }
}

fn field(view: &PlayerView<'_>, guess: &Guess, state: &mut BattleState) {
    let f = view.field();
    let out = &mut state.field;
    let who = |x: Option<(SideId, u8)>| x.and_then(|(s, r)| guess.of_row(s, r).map(|g| (s, g)));
    if let Some(w) = f.weather {
        out.weather = Some(w);
        let setter = who(f.weather_setter);
        out.weather_source = setter.map(|(s, g)| (s, g.id));
        let rock = match w {
            Weather::Sun => i::HEAT_ROCK,
            Weather::Rain => i::DAMP_ROCK,
            Weather::Sand => i::SMOOTH_ROCK,
            _ => i::ICY_ROCK,
        };
        let long = held_then(f.weather_setter_item, setter.map(|x| x.1)) == Some(rock);
        out.weather_turns = match w {
            Weather::HarshSun | Weather::HeavyRain | Weather::StrongWinds => 0,
            _ => (if long { 8u8 } else { 5 }).saturating_sub(f.weather_turns),
        };
    }
    if let Some(t) = f.terrain {
        let _: Terrain = t;
        out.terrain = Some(t);
        let setter = who(f.terrain_setter);
        let long = held_then(f.terrain_setter_item, setter.map(|x| x.1)) == Some(i::TERRAIN_EXTENDER);
        out.terrain_turns = (if long { 8u8 } else { 5 }).saturating_sub(f.terrain_turns);
    }
    let mut up: Vec<(u8, PseudoWeather)> = Vec::new();
    let left = |x: Option<u8>| x.map(|t| 5u8.saturating_sub(t));
    for (x, p) in [
        (f.trick_room, PseudoWeather::TrickRoom),
        (f.gravity, PseudoWeather::Gravity),
        (f.magic_room, PseudoWeather::MagicRoom),
        (f.wonder_room, PseudoWeather::WonderRoom),
    ] {
        if let Some(t) = x {
            up.push((t, p));
        }
    }
    out.trick_room_turns = left(f.trick_room).unwrap_or(0);
    out.gravity_turns = left(f.gravity).unwrap_or(0);
    out.magic_room_turns = left(f.magic_room).unwrap_or(0);
    out.wonder_room_turns = left(f.wonder_room).unwrap_or(0);
    if f.fairy_lock {
        out.fairy_lock_turns = 2u8.saturating_sub(f.fairy_lock_turns);
        up.push((f.fairy_lock_turns, PseudoWeather::FairyLock));
    }
    up.sort_by_key(|x| core::cmp::Reverse(x.0));
    for (_, p) in up {
        out.pseudo_order.push(p);
    }
}
