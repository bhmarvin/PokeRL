//! [`Inputs`]: what the PokeRL v2 model reads, as one `f32` vector.
//!
//! * **Identities.** Every Pokémon's species, ability, item and moves as
//!   ids (the dex id plus 1; 0 is unknown or none), for the model to look
//!   up fixed facts ([`statics`]) and learned embeddings.
//! * **State.** What changes during a battle: HP, status, stages, PP,
//!   volatiles, sides, field.
//! * **Beliefs.** What a foe's set is likely to be ([`SetTable`]).
//! * **Calculations.** Damage, knockout chances, speed and entry damage
//!   from [`damage`](crate::damage), the part of PokeRL's features a
//!   network finds hard to work out for itself.
//!
//! Twelve Pokémon rows of the same shape, the player's first. The player's
//! are in team order, so row `k` is what the action `switch k` sends in and
//! row 0 is the one on the field; the foe's active one leads its rows, the
//! others follow in the order they first appeared. A column's name starts
//! with its row (`own0.`, `foe3.`) and the calculated ones have `calc_`
//! after it, so a model can leave any part out by name.

use pikapro::state::{SideCondition, Terrain, Weather};
use pikapro_data::gen9::{abilities as a, items as i, moves as mv};
use pikapro_data::{Dex, MoveCategory, MoveFlags, MoveId, SpeciesId, Stat, Type};
use pikapro_rl::encode::{Encoder, MonRef, MoveInfo, ViewCtx};
use pikapro_rl::tables::Tables;
use pikapro_view::{AbilityState, ItemState, OwnRequest, PlayerView, PublicVolatiles as V, StatusKind};

use crate::damage::{self, Fighter, Outcome, Scene};
use crate::facts;
use crate::sets::{Belief, SetTable};

const TYPES: [&str; 19] = [
    "normal", "fire", "water", "electric", "grass", "ice", "fighting", "poison", "ground", "flying", "psychic", "bug",
    "rock", "ghost", "dragon", "dark", "steel", "fairy", "stellar",
];
const ROWS: usize = 6;
const MOVES: usize = 4;

/// Where values go: into the vector, or only their names.
trait Sink {
    fn row(&mut self, name: &'static str, index: usize);
    fn put(&mut self, name: &'static str, value: f32);
    /// A one-hot, `hot` past the end for none.
    fn hot(&mut self, names: &[&'static str], hot: usize) {
        for (k, name) in names.iter().enumerate() {
            self.put(name, f32::from(u8::from(k == hot)));
        }
    }
    fn on(&mut self, name: &'static str, on: bool) {
        self.put(name, f32::from(u8::from(on)));
    }
}

struct Values<'a> {
    out: &'a mut [f32],
    at: usize,
}

impl Sink for Values<'_> {
    #[inline(always)]
    fn row(&mut self, _: &'static str, _: usize) {}
    #[inline(always)]
    fn put(&mut self, _: &'static str, value: f32) {
        self.out[self.at] = value;
        self.at += 1;
    }
}

#[derive(Default)]
struct Names {
    row: String,
    names: Vec<String>,
}

impl Sink for Names {
    fn row(&mut self, name: &'static str, index: usize) {
        self.row = if index == usize::MAX { name.to_string() } else { format!("{name}{index}") };
    }
    fn put(&mut self, name: &'static str, _: f32) {
        self.names.push(format!("{}.{name}", self.row));
    }
}

/// One move a Pokémon has or is likely to have.
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    id: Option<MoveId>,
    chance: f32,
    pp: f32,
    revealed: bool,
    disabled: bool,
}

/// One Pokémon, resolved.
#[derive(Clone, Copy)]
struct Row<'a> {
    mon: MonRef<'a>,
    species: SpeciesId,
    fighter: Fighter,
    belief: Belief,
    moves: [Slot; MOVES],
    /// The ability and item it has or most likely has, and the chances.
    ability: (u16, f32),
    item: (u16, f32),
    scarf: f32,
}

/// A stat in random battles: 31 IVs, 85 EVs, no nature.
fn stat(base: u8, level: u8, hp: bool) -> u16 {
    let core = (2 * base as u32 + 31 + 21) * level as u32 / 100;
    (if hp { core + level as u32 + 10 } else { core + 5 }) as u16
}

/// The stats of `species` at `level` in random battles, HP first.
pub fn usual_stats(dex: &Dex, species: SpeciesId, level: u8) -> [u16; 6] {
    let s = dex.species(species);
    let b = &s.base_stats;
    let hp = s.max_hp.unwrap_or_else(|| stat(b[Stat::Hp], level, true));
    let [atk, def, spa, spd, spe] =
        [Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].map(|k| stat(b[k], level, false));
    [hp, atk, def, spa, spd, spe]
}

fn row<'a>(ctx: &ViewCtx<'a>, sets: &SetTable, side: usize, mon: MonRef<'a>) -> Option<Row<'a>> {
    let tables = ctx.tables;
    let dex = tables.dex;
    let own_species = mon.species()?;
    let level = mon.level();
    let shown = mon.moves();
    let (ability, item) = (mon.ability(), mon.item());
    let belief = if side == 1 {
        let base = match mon.base_ability() {
            AbilityState::Known(x) => Some(x),
            AbilityState::Unknown => None,
        };
        let held = match item {
            ItemState::Known(x) | ItemState::Gone { item: Some(x), .. } => Some(Some(x)),
            _ => None,
        };
        let species = mon.details_species().unwrap_or(own_species);
        sets.belief(dex, species, shown.iter().filter_map(|m| m.slot.id()), base, held)
    } else {
        Belief::default()
    };
    let active = mon.active;
    let transformed = active.and_then(|a| a.transformed).map(|t| t.species);
    let species = transformed.unwrap_or(own_species);
    let stats = match mon.exact_stats() {
        Some(s) if transformed.is_none() => s,
        exact => {
            let usual = usual_stats(dex, species, level);
            // Transform copies everything but HP.
            let own_hp = exact.map_or_else(|| usual_stats(dex, own_species, level)[0], |s| s[0]);
            [own_hp, usual[1], usual[2], usual[3], usual[4], usual[5]]
        }
    };

    let (ability_id, ability) = match ability {
        AbilityState::Known(x) => (x, (x.0 + 1, 1.0)),
        AbilityState::Unknown if belief.sets > 0 => (belief.ability.0, (belief.ability.0.0 + 1, belief.ability.1)),
        AbilityState::Unknown => (a::NO_ABILITY, (0, 0.0)),
    };
    let (held, item, scarf) = match item {
        ItemState::Known(x) => (Some(x), (x.0 + 1, 1.0), f32::from(u8::from(x == i::CHOICE_SCARF))),
        ItemState::Unknown if belief.sets > 0 => {
            let (x, p) = belief.item;
            (x, (x.map_or(0, |x| x.0 + 1), p), belief.scarf)
        }
        _ => (None, (0, 1.0), 0.0),
    };

    let mut moves = [Slot::default(); MOVES];
    let mut n = 0;
    for m in shown.iter() {
        let Some(id) = m.slot.id() else { continue };
        let MoveInfo { revealed, disabled, .. } = *m;
        moves[n] = Slot { id: Some(id), chance: 1.0, pp: m.pp_frac(tables), revealed, disabled };
        n += 1;
    }
    for &(id, chance) in &belief.moves[..belief.move_count] {
        if n == MOVES {
            break;
        }
        if !moves[..n].iter().any(|m| m.id == Some(id)) {
            moves[n] = Slot { id: Some(id), chance, pp: 1.0, revealed: false, disabled: false };
            n += 1;
        }
    }

    let max_hp = stats[0].max(1);
    let mut f = Fighter::new(dex, species, level, [stats[1], stats[2], stats[3], stats[4], stats[5]], max_hp);
    f.hp = if mon.own_mon.is_some() {
        mon.hp().0
    } else {
        ((mon.hp_frac() * max_hp as f32).round() as u16).max(u16::from(!mon.is_fainted()))
    };
    f.ability = ability_id;
    f.item = held;
    f.status = mon.status();
    if let Some(t) = mon.types(tables) {
        f.types = [Some(t.set.primary), t.set.secondary, t.added];
        f.own_types = f.types;
    }
    if mon.terastallized() {
        f.tera = mon.tera_type(tables);
        let t = active.and_then(|a| a.types).unwrap_or(dex.species(species).types);
        f.own_types = [Some(t.primary), t.secondary, None];
    }
    f.fainted = ctx.sides[side].fainted;
    f.fallen = f.fainted.min(5);
    if let Some(x) = active {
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
        f.unburden = ability_id == a::UNBURDEN && matches!(mon.item(), ItemState::Gone { .. });
    }
    Some(Row { mon, species, fighter: f, belief, moves, ability, item, scarf })
}

/// What one move does to one target.
#[derive(Clone, Copy, Default)]
struct Blow {
    /// The average damage in parts of the target's full HP, a miss aside.
    part: f32,
    /// The chance that it knocks the target out, misses counted.
    ko: f32,
    immune: bool,
    /// The type chart's exponent.
    effect: f32,
}

/// The chance that `id` hits.
fn accuracy(dex: &Dex, att: &Fighter, def: &Fighter, scene: &Scene, id: MoveId) -> f32 {
    let Some(base) = dex.move_(id).accuracy else { return 1.0 };
    if att.ability == a::NO_GUARD || def.ability == a::NO_GUARD {
        return 1.0;
    }
    let rain = matches!(scene.weather, Some(Weather::Rain | Weather::HeavyRain));
    let sun = matches!(scene.weather, Some(Weather::Sun | Weather::HarshSun));
    let base = match id {
        mv::HURRICANE | mv::THUNDER if rain => return 1.0,
        mv::HURRICANE | mv::THUNDER if sun => 50,
        mv::BLIZZARD if scene.weather == Some(Weather::Snow) => return 1.0,
        _ => base,
    };
    let stage = (att.boosts[5] - def.boosts[6]).clamp(-6, 6) as f32;
    let stage = if stage >= 0.0 { (3.0 + stage) / 3.0 } else { 3.0 / (3.0 - stage) };
    (f32::from(base) / 100.0 * stage).min(1.0)
}

fn blow(dex: &Dex, att: &Fighter, def: &Fighter, scene: &Scene, id: MoveId) -> Blow {
    let first = damage::damage(dex, att, def, scene, id, 1);
    let h = match first {
        Outcome::Hit(h) => h,
        Outcome::Immune => return Blow { immune: true, ..Blow::default() },
        Outcome::NoFormula => return Blow::default(),
    };
    // Triple Axel's hits grow: 1, 2 and 3 times the first.
    let hits = match id {
        mv::TRIPLE_AXEL | mv::TRIPLE_KICK => 6.0,
        _ if att.ability == a::SKILL_LINK => h.hits.1 as f32,
        _ => h.mean_hits(),
    };
    let (lo, hi) = (h.min() as f32 * hits, h.max() as f32 * hits);
    let (hp, full) = (def.hp as f32, def.max_hp as f32);
    let ko = if lo >= hp {
        1.0
    } else if hi < hp {
        0.0
    } else {
        (0..16).filter(|&n| h.roll(n) as f32 * hits >= hp).count() as f32 / 16.0
    };
    Blow {
        part: ((lo + hi) / 2.0 / full).min(2.0),
        ko: ko * accuracy(dex, att, def, scene, id),
        immune: false,
        effect: h.type_mod as f32,
    }
}

/// The part of its HP that `f` loses on entering.
fn entry(f: &Fighter, hazards: [u8; 2], gravity: bool) -> f32 {
    if f.item == Some(i::HEAVY_DUTY_BOOTS) || f.ability == a::MAGIC_GUARD {
        return 0.0;
    }
    let mut lost = 0.0;
    if hazards[0] > 0 {
        let e: i32 = f.types.iter().flatten().map(|&t| match Type::Rock.against(t) {
            pikapro_data::Effectiveness::Exp(n) => n as i32,
            _ => 0,
        }).sum();
        lost += 0.125 * 2f32.powi(e);
    }
    if f.grounded(gravity) {
        lost += [0.0, 1.0 / 8.0, 1.0 / 6.0, 1.0 / 4.0][hazards[1].min(3) as usize];
    }
    lost
}

/// The field the rows meet on.
struct Ground {
    weather: Option<Weather>,
    terrain: Option<Terrain>,
    gravity: bool,
    trick_room: bool,
    /// By side: Reflect, Light Screen, Aurora Veil, Tailwind.
    screens: [[bool; 4]; 2],
    hazards: [[u8; 2]; 2],
}

impl Ground {
    fn new(ctx: &ViewCtx<'_>) -> Ground {
        let f = ctx.view.field();
        let up = |s: usize, c| ctx.sides[s].conditions[c as usize].layers;
        Ground {
            weather: f.weather,
            terrain: f.terrain,
            gravity: f.gravity.is_some(),
            trick_room: f.trick_room.is_some(),
            screens: [0, 1].map(|s| {
                [SideCondition::Reflect, SideCondition::LightScreen, SideCondition::AuroraVeil, SideCondition::Tailwind]
                    .map(|c| up(s, c) > 0)
            }),
            hazards: [0, 1].map(|s| [up(s, SideCondition::StealthRock), up(s, SideCondition::Spikes)]),
        }
    }

    /// `att` of `side` attacking `def`, and the chance that it goes first
    /// with an ordinary move.
    fn scene(&self, side: usize, att: &Row<'_>, def: &Row<'_>) -> (Scene, f32) {
        let (af, df) = (&att.fighter, &def.fighter);
        let screens = self.screens[1 - side];
        let mut s = Scene {
            weather: facts::weather(self.weather, [af.ability, df.ability]),
            terrain: self.terrain,
            gravity: self.gravity,
            reflect: screens[0],
            light_screen: screens[1],
            aurora_veil: screens[2],
            ..Scene::default()
        };
        // With and without a Choice Scarf where one is only possible.
        let speeds = |r: &Row<'_>, tailwind: bool| {
            let (mut plain, mut scarf) = (r.fighter, r.fighter);
            if r.scarf > 0.0 && r.scarf < 1.0 {
                plain.item = plain.item.filter(|&x| x != i::CHOICE_SCARF);
                scarf.item = Some(i::CHOICE_SCARF);
            }
            [(plain.speed(&s, tailwind), 1.0 - r.scarf), (scarf.speed(&s, tailwind), r.scarf)]
        };
        let (own, foe) = (speeds(att, self.screens[side][3]), speeds(def, self.screens[1 - side][3]));
        let mut first = 0.0;
        for (x, p) in own {
            for (y, q) in foe {
                first += p * q * if x == y { 0.5 } else { f32::from(u8::from((x > y) != self.trick_room)) };
            }
        }
        s.speeds = (own[usize::from(att.scarf >= 0.5)].0, foe[usize::from(def.scarf >= 0.5)].0);
        s.last = first < 0.5;
        s.target_acted = s.last;
        (s, first)
    }
}

type Blows = [Blow; MOVES];

fn blows(dex: &Dex, att: &Row<'_>, fighter: &Fighter, def: &Fighter, scene: &Scene) -> Blows {
    att.moves.map(|m| m.id.map_or_else(Blow::default, |id| blow(dex, fighter, def, scene, id)))
}

/// What a row's Pokémon and the foe's active one do to each other.
#[derive(Clone, Copy, Default)]
struct Duel {
    out: Blows,
    into: Blows,
    first: f32,
    entry: f32,
}

const STATUS: [&str; 6] = ["burn", "freeze", "paralysis", "poison", "toxic", "sleep"];
const STATUS_KINDS: [StatusKind; 6] = [
    StatusKind::Burn,
    StatusKind::Freeze,
    StatusKind::Paralysis,
    StatusKind::Poison,
    StatusKind::Toxic,
    StatusKind::Sleep,
];
const MOVE_COLUMNS: [[&str; 5]; MOVES] = [
    ["move0_id", "move0_chance", "move0_pp", "move0_revealed", "move0_disabled"],
    ["move1_id", "move1_chance", "move1_pp", "move1_revealed", "move1_disabled"],
    ["move2_id", "move2_chance", "move2_pp", "move2_revealed", "move2_disabled"],
    ["move3_id", "move3_chance", "move3_pp", "move3_revealed", "move3_disabled"],
];
const OUT_COLUMNS: [[&str; 4]; MOVES] = [
    ["calc_out0_damage", "calc_out0_ko", "calc_out0_immune", "calc_out0_effect"],
    ["calc_out1_damage", "calc_out1_ko", "calc_out1_immune", "calc_out1_effect"],
    ["calc_out2_damage", "calc_out2_ko", "calc_out2_immune", "calc_out2_effect"],
    ["calc_out3_damage", "calc_out3_ko", "calc_out3_immune", "calc_out3_effect"],
];
const IN_COLUMNS: [[&str; 2]; MOVES] = [
    ["calc_in0_damage", "calc_in0_ko"],
    ["calc_in1_damage", "calc_in1_ko"],
    ["calc_in2_damage", "calc_in2_ko"],
    ["calc_in3_damage", "calc_in3_ko"],
];

/// The hardest hit, likely moves weighing more.
fn worst(att: &Row<'_>, blows: &Blows, of: fn(&Blow) -> f32) -> f32 {
    att.moves.iter().zip(blows).map(|(m, b)| m.chance * of(b)).fold(0.0, f32::max)
}

fn mon<S: Sink>(s: &mut S, dex: &Dex, tables: &Tables, sets: &SetTable, side: usize, r: Option<&Row<'_>>, duel: &Duel) {
    let id = |x: u16| f32::from(x);
    let m = r.map(|r| &r.mon);
    let f = r.map(|r| &r.fighter);
    s.put("species_id", r.map_or(0.0, |r| id(r.species.0 + 1)));
    s.put("ability_id", r.map_or(0.0, |r| id(r.ability.0)));
    s.put("item_id", r.map_or(0.0, |r| id(r.item.0)));
    for (k, names) in MOVE_COLUMNS.iter().enumerate() {
        s.put(names[0], r.and_then(|r| r.moves[k].id).map_or(0.0, |m| id(m.0 + 1)));
    }

    s.on("present", r.is_some());
    s.on("active", m.is_some_and(|m| m.is_active()));
    s.on("fainted", m.is_some_and(|m| m.is_fainted()));
    s.put("hp", m.map_or(0.0, |m| m.hp_frac()));
    s.put("level", m.map_or(0.0, |m| f32::from(m.level()) / 100.0));
    let status = m.map_or(StatusKind::None, |m| m.status());
    s.hot(&STATUS, STATUS_KINDS.iter().position(|&x| x == status).unwrap_or(9));
    s.put("status_turns", m.map_or(0.0, |m| f32::from(m.status_turns().min(8)) / 8.0));
    for (k, name) in ["max_hp", "attack", "defense", "special_attack", "special_defense", "speed"].into_iter().enumerate() {
        let x = f.map_or(0, |f| if k == 0 { f.max_hp } else { f.stats[k - 1] });
        s.put(name, f32::from(x) / 400.0);
    }
    let names = ["stage_attack", "stage_defense", "stage_special_attack", "stage_special_defense", "stage_speed", "stage_accuracy", "stage_evasion"];
    for (k, name) in names.into_iter().enumerate() {
        s.put(name, f.map_or(0.0, |f| f32::from(f.boosts[k]) / 6.0));
    }
    const NOW: [&str; 18] = [
        "type_normal", "type_fire", "type_water", "type_electric", "type_grass", "type_ice", "type_fighting",
        "type_poison", "type_ground", "type_flying", "type_psychic", "type_bug", "type_rock", "type_ghost",
        "type_dragon", "type_dark", "type_steel", "type_fairy",
    ];
    for (k, name) in NOW.into_iter().enumerate() {
        s.on(name, f.is_some_and(|f| facts::is_type(&f.types, Type::ALL[k])));
    }
    const TERA: [&str; 19] = [
        "tera_normal", "tera_fire", "tera_water", "tera_electric", "tera_grass", "tera_ice", "tera_fighting",
        "tera_poison", "tera_ground", "tera_flying", "tera_psychic", "tera_bug", "tera_rock", "tera_ghost",
        "tera_dragon", "tera_dark", "tera_steel", "tera_fairy", "tera_stellar",
    ];
    s.on("terastallized", m.is_some_and(|m| m.terastallized()));
    let known = m.and_then(|m| m.tera_type(tables));
    let chances = match (r, known) {
        (Some(r), None) if side == 1 => sets.tera(dex, r.mon.details_species().unwrap_or(r.species)),
        _ => None,
    };
    for (k, name) in TERA.into_iter().enumerate() {
        s.put(name, chances.map_or(f32::from(u8::from(known.is_some_and(|t| t as usize == k))), |c| c[k]));
    }
    s.put("ability_chance", r.map_or(0.0, |r| r.ability.1));
    s.put("item_chance", r.map_or(0.0, |r| r.item.1));
    s.on("item_lost", m.is_some_and(|m| matches!(m.item(), ItemState::Gone { .. } | ItemState::NoItem)));
    s.put("scarf_chance", r.map_or(0.0, |r| r.scarf));
    // 1 once the set is known, falling as more sets fit.
    s.put("set_known", r.map_or(0.0, |r| if side == 0 { 1.0 } else { 1.0 / (r.belief.sets.max(1) as f32) }));
    for (k, names) in MOVE_COLUMNS.iter().enumerate() {
        let x = r.map_or_else(Slot::default, |r| r.moves[k]);
        s.put(names[1], x.chance);
        s.put(names[2], x.pp);
        s.on(names[3], x.revealed);
        s.on(names[4], x.disabled);
    }

    for (names, b) in OUT_COLUMNS.iter().zip(&duel.out) {
        s.put(names[0], b.part);
        s.put(names[1], b.ko);
        s.on(names[2], b.immune);
        s.put(names[3], b.effect / 2.0);
    }
    for (names, b) in IN_COLUMNS.iter().zip(&duel.into) {
        s.put(names[0], b.part);
        s.put(names[1], b.ko);
    }
    s.put("calc_best_out", duel.out.iter().map(|b| b.part).fold(0.0, f32::max));
    s.put("calc_best_out_ko", duel.out.iter().map(|b| b.ko).fold(0.0, f32::max));
    s.put("calc_worst_in", duel.into.iter().map(|b| b.part).fold(0.0, f32::max));
    s.put("calc_worst_in_ko", duel.into.iter().map(|b| b.ko).fold(0.0, f32::max));
    s.put("calc_goes_first", duel.first);
    s.put("calc_entry", duel.entry);
}

/// What lasts while a Pokémon stays on the field.
fn stint<S: Sink>(s: &mut S, r: Option<&Row<'_>>) {
    let a = r.and_then(|r| r.mon.active);
    let id = |m: Option<MoveId>| m.map_or(0.0, |m| f32::from(m.0 + 1));
    s.put("last_move_id", id(a.and_then(|a| a.last_move)));
    s.put("locked_move_id", id(a.and_then(|a| a.encore_move.or(a.locked_move))));
    const FLAGS: [(&str, u64); 30] = [
        ("substitute", V::SUBSTITUTE),
        ("confusion", V::CONFUSION),
        ("taunt", V::TAUNT),
        ("encore", V::ENCORE),
        ("disable", V::DISABLE),
        ("leech_seed", V::LEECH_SEED),
        ("yawn", V::YAWN),
        ("perish_song", V::PERISH_SONG),
        ("curse", V::CURSE),
        ("torment", V::TORMENT),
        ("salt_cure", V::SALT_CURE),
        ("syrup_bomb", V::SYRUP_BOMB),
        ("throat_chop", V::THROAT_CHOP),
        ("heal_block", V::HEAL_BLOCK),
        ("trapped", V::TRAPPED | V::NO_RETREAT),
        ("partially_trapped", V::PARTIALLY_TRAPPED),
        ("smack_down", V::SMACK_DOWN),
        ("magnet_rise", V::MAGNET_RISE),
        ("aqua_ring", V::AQUA_RING | V::INGRAIN),
        ("charge", V::CHARGE),
        ("focus_energy", V::FOCUS_ENERGY),
        ("glaive_rush", V::GLAIVE_RUSH),
        ("type_changed", V::TYPE_CHANGE | V::TYPE_ADD),
        ("transformed", V::TRANSFORMED),
        ("flash_fire", V::FLASH_FIRE),
        ("paradox_boost", V::PARADOX_BOOST),
        ("must_recharge", V::MUST_RECHARGE),
        ("charging", V::CHARGING),
        ("locked", V::LOCKED_MOVE),
        ("slow_start", V::SLOW_START),
    ];
    for (name, bit) in FLAGS {
        s.on(name, a.is_some_and(|a| a.volatiles.has(bit)));
    }
    let c = a.map(|a| a.counters).unwrap_or_default();
    s.put("perish_count", f32::from(c.perish) / 3.0);
    s.put("protect_chain", f32::from(c.protect_chain.min(3)) / 3.0);
    s.put("confusion_turns", f32::from(c.confusion_turns.min(5)) / 5.0);
    s.put("taunt_turns", f32::from(c.taunt_turns.min(4)) / 4.0);
    s.put("encore_turns", f32::from(c.encore_turns.min(4)) / 4.0);
    s.put("turns_active", a.map_or(0.0, |a| f32::from(a.turns_active.min(10)) / 10.0));
    s.on("moved_this_turn", a.is_some_and(|a| a.moved_this_turn));
}

const CONDITIONS: [(&str, &str, SideCondition, f32); 9] = [
    ("reflect", "reflect_turns", SideCondition::Reflect, 1.0),
    ("light_screen", "light_screen_turns", SideCondition::LightScreen, 1.0),
    ("aurora_veil", "aurora_veil_turns", SideCondition::AuroraVeil, 1.0),
    ("tailwind", "tailwind_turns", SideCondition::Tailwind, 1.0),
    ("safeguard", "safeguard_turns", SideCondition::Safeguard, 1.0),
    ("stealth_rock", "", SideCondition::StealthRock, 1.0),
    ("spikes", "", SideCondition::Spikes, 3.0),
    ("toxic_spikes", "", SideCondition::ToxicSpikes, 2.0),
    ("sticky_web", "", SideCondition::StickyWeb, 1.0),
];

fn side<S: Sink>(s: &mut S, ctx: &ViewCtx<'_>, side: usize, rows: &[Option<Row<'_>>; ROWS]) {
    let x = ctx.sides[side];
    let size = f32::from(x.team_size.clamp(1, 6));
    s.put("left", 1.0 - f32::from(x.fainted) / size);
    s.put("unseen", (size - rows.iter().flatten().count() as f32).max(0.0) / 6.0);
    let hp: f32 = rows.iter().flatten().map(|r| r.mon.hp_frac()).sum();
    let unseen = size - rows.iter().flatten().count() as f32;
    s.put("hp", (hp + unseen.max(0.0)) / size);
    s.on("tera_used", x.tera_used);
    for (name, turns, c, most) in CONDITIONS {
        let v = x.conditions[c as usize];
        s.put(name, f32::from(v.layers) / most);
        if !turns.is_empty() {
            s.put(turns, if v.layers > 0 { f32::from(v.turns.min(8)) / 8.0 } else { 0.0 });
        }
    }
    let slot = &x.slot_conditions[0];
    s.on("wish", slot.wish.is_some());
    s.on("healing_wish", slot.healing_wish || slot.lunar_dance);
    s.on("future_sight", x.future[0].move_id.is_some());
}

fn field<S: Sink>(s: &mut S, ctx: &ViewCtx<'_>) {
    let f = ctx.view.field();
    const WEATHERS: [Weather; 7] = [
        Weather::Sun,
        Weather::Rain,
        Weather::Sand,
        Weather::Snow,
        Weather::HarshSun,
        Weather::HeavyRain,
        Weather::StrongWinds,
    ];
    let hot = WEATHERS.iter().position(|&w| Some(w) == f.weather).unwrap_or(9);
    s.hot(&["sun", "rain", "sand", "snow", "harsh_sun", "heavy_rain", "strong_winds"], hot);
    s.put("weather_turns", f32::from(f.weather_turns.min(8)) / 8.0);
    const TERRAINS: [Terrain; 4] = [Terrain::Electric, Terrain::Grassy, Terrain::Misty, Terrain::Psychic];
    let hot = TERRAINS.iter().position(|&t| Some(t) == f.terrain).unwrap_or(9);
    s.hot(&["electric_terrain", "grassy_terrain", "misty_terrain", "psychic_terrain"], hot);
    s.put("terrain_turns", f32::from(f.terrain_turns.min(8)) / 8.0);
    s.on("trick_room", f.trick_room.is_some());
    s.put("trick_room_turns", f32::from(f.trick_room.unwrap_or(0).min(5)) / 5.0);
    s.on("gravity", f.gravity.is_some());
    s.on("magic_room", f.magic_room.is_some());
    s.on("wonder_room", f.wonder_room.is_some());
    s.put("turn", f32::from(ctx.view.turn().min(100)) / 100.0);
    s.on("must_switch", matches!(ctx.view.own.request, OwnRequest::ForceSwitch { .. }));
    s.on("waiting", matches!(ctx.view.own.request, OwnRequest::Wait));
}

fn write<S: Sink>(s: &mut S, view: &PlayerView<'_>, tables: &Tables, sets: &SetTable) {
    let ctx = ViewCtx::new(view, tables);
    let dex = tables.dex;
    let mut rows: [[Option<Row<'_>>; ROWS]; 2] = [[None; ROWS]; 2];
    for m in ctx.mons[0].iter().filter(|m| m.present()) {
        if let Some(to) = rows[0].get_mut(m.team_pos.unwrap_or(m.row) as usize) {
            *to = row(&ctx, sets, 0, *m);
        }
    }
    let mut n = 1;
    for m in ctx.mons[1].iter().filter(|m| m.present()) {
        let to = if m.is_active() { 0 } else { n.min(ROWS - 1) };
        n += usize::from(to > 0);
        rows[1][to] = row(&ctx, sets, 1, *m);
    }

    let ground = Ground::new(&ctx);
    let mut duels = [[Duel::default(); ROWS]; 2];
    for side in 0..2 {
        let hazards = ground.hazards[side];
        let Some(foe) = rows[1 - side][0].as_ref() else { continue };
        for (r, duel) in rows[side].iter().zip(&mut duels[side]) {
            let Some(r) = r.as_ref().filter(|r| !r.mon.is_fainted()) else { continue };
            duel.entry = entry(&r.fighter, hazards, ground.gravity);
            if foe.mon.is_fainted() {
                continue;
            }
            let (out, first) = ground.scene(side, r, foe);
            let (into, _) = ground.scene(1 - side, foe, r);
            duel.out = blows(dex, r, &r.fighter, &foe.fighter, &out);
            duel.into = blows(dex, foe, &foe.fighter, &r.fighter, &into);
            duel.first = first;
        }
    }
    for (k, name) in ["own", "foe"].into_iter().enumerate() {
        for j in 0..ROWS {
            s.row(name, j);
            mon(s, dex, tables, sets, k, rows[k][j].as_ref(), &duels[k][j]);
        }
    }
    for (k, name) in ["own_active", "foe_active"].into_iter().enumerate() {
        s.row(name, usize::MAX);
        stint(s, rows[k][0].as_ref());
    }
    // If the player's active Pokémon Terastallized now.
    s.row("tera", usize::MAX);
    let mut tera = Duel::default();
    let can = !ctx.sides[0].tera_used;
    if let (Some(r), Some(foe), true) = (&rows[0][0], &rows[1][0], can)
        && let Some(ty) = r.mon.tera_type(tables)
        && !r.mon.is_fainted()
        && !foe.mon.is_fainted()
    {
        let changed = r.fighter.with_tera(ty);
        let after = Row { fighter: changed, ..*r };
        tera.out = blows(dex, r, &changed, &foe.fighter, &ground.scene(0, &after, foe).0);
        tera.into = blows(dex, foe, &foe.fighter, &changed, &ground.scene(1, foe, &after).0);
    }
    s.on("possible", can);
    for (names, b) in OUT_COLUMNS.iter().zip(&tera.out) {
        s.put(names[0], b.part);
        s.put(names[1], b.ko);
    }
    for (names, b) in IN_COLUMNS.iter().zip(&tera.into) {
        s.put(names[0], b.part);
        s.put(names[1], b.ko);
    }
    s.row("threat", usize::MAX);
    let (mut part, mut ko) = (0.0, 0.0);
    if let Some(foe) = &rows[1][0] {
        part = worst(foe, &duels[0][0].into, |b| b.part);
        ko = worst(foe, &duels[0][0].into, |b| b.ko);
    }
    s.put("calc_damage", part);
    s.put("calc_ko", ko);
    for (k, name) in ["own_side", "foe_side"].into_iter().enumerate() {
        s.row(name, usize::MAX);
        side(s, &ctx, k, &rows[k]);
    }
    s.row("field", usize::MAX);
    field(s, &ctx);
}

/// The observation (see the module documentation).
#[derive(Clone, Debug)]
pub struct Inputs {
    sets: &'static SetTable,
    columns: Vec<String>,
}

impl Inputs {
    /// For Gen 9 random battles. The first call takes a few seconds: it
    /// counts the sets.
    pub fn new() -> Inputs {
        use pikapro::{Battle, BattleOptions, Format, Seed, SideId};
        use pikapro_view::{HpReport, OwnOverlay, PublicTracker, ViewConfig};
        let format = Format::gen9_random_battle();
        let sets = SetTable::shared();
        let g = pikapro_teams::TeamGenerator::new(&format, pikapro_teams::Mode::Sets).expect("a random format");
        let teams = [g.team(1), g.team(2)].map(|t| t.expect("a team"));
        let mut b = Battle::new(format.clone(), teams, BattleOptions::new(Seed::fast(1))).expect("a battle");
        let mut public = PublicTracker::new(ViewConfig::new(&format).with_hp(HpReport::Percent));
        for e in b.drain_events() {
            public.apply(&e);
        }
        let own = OwnOverlay::from_battle(&b, SideId::P1);
        let view = PlayerView::new(SideId::P1, &public, &own);
        let mut names = Names::default();
        write(&mut names, &view, &Tables::for_format(&format), sets);
        Inputs { sets, columns: names.names }
    }

    /// The name of every value, in order.
    pub fn columns(&self) -> &[String] {
        &self.columns
    }
}

impl Default for Inputs {
    fn default() -> Inputs {
        Inputs::new()
    }
}

impl Encoder for Inputs {
    fn size(&self) -> usize {
        self.columns.len()
    }

    fn encode(&self, view: &PlayerView<'_>, tables: &Tables, out: &mut [f32]) {
        let mut s = Values { out, at: 0 };
        write(&mut s, view, tables, self.sets);
        debug_assert_eq!(s.at, self.columns.len());
    }
}

/// Fixed facts by id, for the model to look up: row 0 is no id, row `k + 1`
/// the dex's `k`.
#[derive(Clone, Debug)]
pub struct Statics {
    pub names: Vec<&'static str>,
    pub rows: Vec<Vec<f32>>,
}

/// The fixed facts of every species and every move, in that order.
pub fn statics(dex: &Dex) -> [Statics; 2] {
    let mut species = Statics { names: Vec::new(), rows: Vec::new() };
    species.names.extend(["base_hp", "base_attack", "base_defense", "base_special_attack", "base_special_defense", "base_speed", "weight"]);
    species.names.extend(&TYPES[..18]);
    species.rows.push(vec![0.0; species.names.len()]);
    for s in dex.species.iter() {
        let b = &s.base_stats;
        let mut row: Vec<f32> = [Stat::Hp, Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].map(|k| f32::from(b[k]) / 150.0).into();
        row.push((f32::from(s.weight_hg) / 10.0 + 1.0).ln() / 7.0);
        row.extend((0..18).map(|k| f32::from(u8::from(s.types.primary as usize == k || s.types.secondary.is_some_and(|t| t as usize == k)))));
        species.rows.push(row);
    }
    let mut moves = Statics { names: Vec::new(), rows: Vec::new() };
    moves.names.extend([
        "power", "accuracy", "never_misses", "pp", "priority", "physical", "special", "status", "contact", "sound",
        "punch", "bite", "slicing", "bullet", "high_crit", "multihit", "drain", "recoil", "heals", "pivots",
        "forces_out", "faints_user", "hazard", "clears_hazards", "screen", "weather", "terrain", "protects",
        "inflicts_status", "secondary_chance", "raises_own", "lowers_own", "lowers_foe", "flinch",
    ]);
    moves.names.extend(TYPES);
    moves.rows.push(vec![0.0; moves.names.len()]);
    for m in dex.moves.iter() {
        let on = |b: bool| f32::from(u8::from(b));
        let flag = |f| on(m.flags.contains(f));
        let up = |b: Option<pikapro_data::StatBoosts>, sign: i32| -> f32 {
            b.map_or(0.0, |b| b.stages.iter().map(|&x| (sign * i32::from(x)).max(0)).sum::<i32>() as f32 / 6.0)
        };
        let of = |x: Option<pikapro_data::Fraction>| x.map_or(0.0, |x| x.numerator as f32 / x.denominator as f32);
        let self_target = matches!(m.target, pikapro_data::MoveTarget::User);
        let sides = m.side_condition.unwrap_or("");
        let hazard = ["stealthrock", "spikes", "toxicspikes", "stickyweb"].contains(&sides);
        let clears = ["Rapid Spin", "Defog", "Mortal Spin", "Tidy Up", "Court Change"].contains(&m.name);
        let screen = ["reflect", "lightscreen", "auroraveil"].contains(&sides);
        let sec = m.secondaries;
        let mut row = vec![
            f32::from(m.base_power) / 150.0,
            f32::from(m.accuracy.unwrap_or(100)) / 100.0,
            on(m.accuracy.is_none()),
            f32::from(m.pp) / 40.0,
            f32::from(m.priority) / 5.0,
            on(m.category == MoveCategory::Physical),
            on(m.category == MoveCategory::Special),
            on(m.category == MoveCategory::Status),
            flag(MoveFlags::CONTACT),
            flag(MoveFlags::SOUND),
            flag(MoveFlags::PUNCH),
            flag(MoveFlags::BITE),
            flag(MoveFlags::SLICING),
            flag(MoveFlags::BULLET),
            on(m.crit_ratio > 1),
            m.multihit.map_or(0.0, |(lo, hi)| (lo + hi) as f32 / 10.0),
            of(m.drain),
            of(m.recoil),
            of(m.heal).max(flag(MoveFlags::HEAL) * on(m.category == MoveCategory::Status) * 0.5),
            on(m.self_switch.is_some()),
            on(m.force_switch),
            on(m.self_destruct),
            on(hazard),
            on(clears),
            on(screen),
            on(m.weather.is_some()),
            on(m.terrain.is_some()),
            on(m.name == "Protect" || m.unmodelled.contains(&"stallingMove")),
            on(m.status.is_some()).max(sec.iter().filter(|s| s.status.is_some()).map(|s| f32::from(s.chance) / 100.0).fold(0.0, f32::max)),
            sec.iter().map(|s| f32::from(s.chance) / 100.0).fold(0.0, f32::max),
            up(m.self_boosts, 1).max(if self_target { up(m.boosts, 1) } else { 0.0 }),
            up(m.self_boosts, -1).max(if self_target { up(m.boosts, -1) } else { 0.0 }),
            (if self_target { 0.0 } else { up(m.boosts, -1) }).max(sec.iter().map(|s| up(s.boosts, -1) * f32::from(s.chance) / 100.0).fold(0.0, f32::max)),
            sec.iter().filter(|s| s.volatile_status == Some("flinch")).map(|s| f32::from(s.chance) / 100.0).fold(0.0, f32::max),
        ];
        row.extend((0..19).map(|k| on(m.ty as usize == k)));
        moves.rows.push(row);
    }
    [species, moves]
}


