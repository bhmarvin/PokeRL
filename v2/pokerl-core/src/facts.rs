//! [`Fighter`]s and [`Scene`]s from a battle's state, every fact known.
//! What one player knows of them is the encoder's business.

use pikapro::state::{MoveResult, Volatiles, Weather};
use pikapro::{BattleState, Position, SideId};
use pikapro_data::gen9::abilities as a;
use pikapro_data::{AbilityId, Dex, Stat, Type};
use pikapro_view::{ActiveView, PublicVolatiles as V, StatusKind};

use crate::damage::{Fighter, Scene};

/// The Pokémon at `pos` (a position in its team, active or not).
pub fn fighter(dex: &Dex, state: &BattleState, pos: Position) -> Fighter {
    let side = state.side(pos.side);
    let m = &side.team[pos.slot as usize];
    let c = &m.volatile_counters;
    let species = match c.transform {
        Some(t) if m.volatiles.has(Volatiles::TRANSFORMED) => t.species,
        _ => m.species,
    };
    let stats = [Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].map(|s| m.stats[s]);
    let added = c.added_type;
    let set = |t: pikapro_data::TypeSet, added| [Some(t.primary), t.secondary, added];
    let own = if m.terastallized { c.types.unwrap_or(m.base_types) } else { m.types };
    let b = m.boosts;
    let foe_bits = side_bits(pos.side.foe());
    Fighter {
        hp: m.hp,
        boosts: [b.atk, b.def, b.spa, b.spd, b.spe, b.accuracy, b.evasion],
        types: set(m.types, if m.terastallized { None } else { added }),
        own_types: set(own, added),
        tera: m.terastallized.then_some(m.tera_type),
        stellar_used: m.stellar_boosted,
        ability: m.ability,
        item: m.item,
        status: StatusKind::of(m.status),
        flash_fire: m.volatiles.has(Volatiles::FLASH_FIRE),
        charge: m.volatiles.has(Volatiles::CHARGE),
        paradox: m.volatiles.has(Volatiles::PROTOSYNTHESIS | Volatiles::QUARK_DRIVE).then_some(c.paradox_stat),
        slow_start: c.ability_state.slow_start > 0,
        minimized: m.volatiles.has(Volatiles::MINIMIZE),
        glaive_rush: m.volatiles.has(Volatiles::GLAIVE_RUSH),
        smack_down: m.volatiles.has(Volatiles::SMACK_DOWN),
        ingrain: m.volatiles.has(Volatiles::INGRAIN),
        magnet_rise: m.volatiles.has(Volatiles::MAGNET_RISE),
        unburden: m.volatiles.has(Volatiles::UNBURDEN),
        focused: m.volatiles.has(Volatiles::FOCUS_ENERGY),
        fallen: c.ability_state.fallen,
        fainted: side.total_fainted,
        times_hit: m.record.times_attacked,
        just_in: m.active_turns == 0,
        last_failed: c.move_last_turn == MoveResult::Failed,
        lowered: c.stats_lowered_this_turn,
        hurt: c.damaged_by & foe_bits != 0,
        type_changed: c.ability_state.type_changed,
        charging: m.volatiles.has(Volatiles::TWO_TURN_MOVE),
        ..Fighter::new(dex, species, m.level, stats, m.max_hp())
    }
}

/// What the log shows of a Pokémon on the field (its stages and conditions),
/// put into `f`.
pub fn on_field(f: &mut Fighter, x: &ActiveView) {
    let has = |bit| x.volatiles.has(bit);
    f.boosts = x.boosts;
    f.fallen = x.counters.fallen;
    f.flash_fire = has(V::FLASH_FIRE);
    f.charge = has(V::CHARGE);
    f.paradox = x.boosted_stat.map(|b| b as u8);
    f.slow_start = has(V::SLOW_START);
    f.minimized = has(V::MINIMIZE);
    f.glaive_rush = has(V::GLAIVE_RUSH);
    f.smack_down = has(V::SMACK_DOWN);
    f.ingrain = has(V::INGRAIN);
    f.magnet_rise = has(V::MAGNET_RISE);
    f.focused = has(V::FOCUS_ENERGY);
    f.type_changed = has(V::TYPE_CHANGE);
    f.charging = has(V::CHARGING);
}

/// The bits of `side`'s Pokémon in the engine's `damaged_by`.
fn side_bits(side: SideId) -> u16 {
    0b11_1111 << (6 * side.index())
}

/// The field for `side`'s active Pokémon attacking the one opposite, which
/// has `acted` if it used a move this turn.
pub fn scene(state: &BattleState, side: SideId, pair: (&Fighter, &Fighter), last: bool, acted: bool) -> Scene {
    let f = &state.field;
    let (own, foe) = (&state.side(side).conditions, &state.side(side.foe()).conditions);
    let mut scene = Scene {
        weather: weather(f.weather, [pair.0.ability, pair.1.ability]),
        terrain: f.terrain,
        gravity: f.gravity_turns > 0,
        reflect: foe.reflect > 0,
        light_screen: foe.light_screen > 0,
        aurora_veil: foe.aurora_veil > 0,
        last,
        target_acted: acted,
        speeds: (0, 0),
        last_move: f.last_successful_move,
        crit: false,
    };
    scene.speeds = (pair.0.speed(&scene, own.tailwind > 0), pair.1.speed(&scene, foe.tailwind > 0));
    scene
}

/// The weather in effect with these abilities on the field.
pub fn weather(weather: Option<Weather>, active: [AbilityId; 2]) -> Option<Weather> {
    weather.filter(|_| !active.iter().any(|&x| matches!(x, a::AIR_LOCK | a::CLOUD_NINE)))
}

/// Whether `types` holds `ty`.
pub fn is_type(types: &[Option<Type>; 3], ty: Type) -> bool {
    types.contains(&Some(ty))
}
