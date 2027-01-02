//! Showdown's Gen 9 damage formula on plain facts, for the model's inputs.
//!
//! The engine works damage out inside a running battle. A model needs it for
//! hundreds of matchups at every decision, most of them about Pokémon on the
//! bench and sets that are only guessed, so this is the same formula on two
//! [`Fighter`]s and a [`Scene`]. It follows `getDamage` and `modifyDamage`
//! step by step with their rounding: `damage_check` compares its 16 rolls
//! with what the engine deals.
//!
//! It covers what Gen 9 random battles can bring (singles). Left out on
//! purpose, because they aren't a formula: Counter, Mirror Coat and Metal
//! Burst.

use pikapro::stats::{apply_stage, modify};
use pikapro::typing::{self, AbilityFact, GroundFacts, MoveUser};
use pikapro::state::{Terrain, Weather};
use pikapro_data::gen9::{abilities as a, items as i, moves as mv, species as s};
use pikapro_data::{
    AbilityFlags, AbilityId, Dex, Effectiveness, ItemId, MoveCategory, MoveFlags, MoveId, SpeciesId, Type,
};
use pikapro_view::StatusKind;

/// Indices into [`Fighter::stats`] and the first five of
/// [`Fighter::boosts`].
pub const ATK: usize = 0;
pub const DEF: usize = 1;
pub const SPA: usize = 2;
pub const SPD: usize = 3;
pub const SPE: usize = 4;

/// What the formula reads of one Pokémon.
#[derive(Clone, Copy, Debug)]
pub struct Fighter {
    pub species: SpeciesId,
    pub level: u8,
    /// Attack, Defense, Special Attack, Special Defense, Speed, before
    /// stages.
    pub stats: [u16; 5],
    pub hp: u16,
    pub max_hp: u16,
    /// Stages: the five stats, accuracy, evasion.
    pub boosts: [i8; 7],
    /// Its types now (the Tera type once Terastallized) and an added one.
    pub types: [Option<Type>; 3],
    /// Its types without Terastallization.
    pub own_types: [Option<Type>; 3],
    /// The type it has Terastallized into.
    pub tera: Option<Type>,
    /// Stellar only: the types (as bits) whose one-time boost is used up.
    pub stellar_used: u32,
    pub ability: AbilityId,
    pub item: Option<ItemId>,
    pub status: StatusKind,
    /// Flash Fire has been lit.
    pub flash_fire: bool,
    /// Charge: the next Electric move doubles.
    pub charge: bool,
    /// The stat Protosynthesis or Quark Drive raises (an index as above).
    pub paradox: Option<u8>,
    pub slow_start: bool,
    pub minimized: bool,
    pub glaive_rush: bool,
    pub smack_down: bool,
    pub ingrain: bool,
    pub magnet_rise: bool,
    /// Unburden is running.
    pub unburden: bool,
    /// Disguise or Ice Face is still whole.
    pub face: bool,
    /// Focus Energy.
    pub focused: bool,
    /// Supreme Overlord's count.
    pub fallen: u8,
    /// Team members fainted so far (Last Respects).
    pub fainted: u8,
    /// Hits taken so far (Rage Fist).
    pub times_hit: u8,
    /// It came in this turn (Stakeout doubles against it).
    pub just_in: bool,
    /// Its last move failed (Stomping Tantrum).
    pub last_failed: bool,
    /// Its stats were lowered this turn (Lash Out).
    pub lowered: bool,
    /// The other side hit it this turn (Avalanche).
    pub hurt: bool,
    /// Protean or Libero has already changed its type since it came in.
    pub type_changed: bool,
    /// It is halfway through a two-turn move (Meteor Beam's boost is in).
    pub charging: bool,
}

impl Fighter {
    /// A healthy Pokémon with these facts and nothing going on.
    pub fn new(dex: &Dex, species: SpeciesId, level: u8, stats: [u16; 5], max_hp: u16) -> Fighter {
        let t = dex.species(species).types;
        let types = [Some(t.primary), t.secondary, None];
        Fighter {
            species,
            level,
            stats,
            hp: max_hp,
            max_hp,
            boosts: [0; 7],
            types,
            own_types: types,
            tera: None,
            stellar_used: 0,
            ability: a::NO_ABILITY,
            item: None,
            status: StatusKind::None,
            flash_fire: false,
            charge: false,
            paradox: None,
            slow_start: false,
            minimized: false,
            glaive_rush: false,
            smack_down: false,
            ingrain: false,
            magnet_rise: false,
            unburden: false,
            face: matches!(species, s::MIMIKYU | s::EISCUE),
            focused: false,
            fallen: 0,
            fainted: 0,
            times_hit: 0,
            just_in: false,
            last_failed: false,
            lowered: false,
            hurt: false,
            type_changed: false,
            charging: false,
        }
    }

    /// The same Pokémon Terastallized into `ty` (formes that change with it
    /// aside: give those their own species and stats).
    pub fn with_tera(mut self, ty: Type) -> Fighter {
        self.tera = Some(ty);
        if ty != Type::Stellar {
            self.types = [Some(ty), None, None];
        }
        self
    }

    pub fn has_type(&self, ty: Type) -> bool {
        self.types.contains(&Some(ty))
    }

    fn statused(&self) -> bool {
        self.status != StatusKind::None
    }

    fn poisoned(&self) -> bool {
        matches!(self.status, StatusKind::Poison | StatusKind::Toxic)
    }

    /// Whether it touches the ground.
    pub fn grounded(&self, gravity: bool) -> bool {
        self.grounded_by(gravity, self.ability)
    }

    fn grounded_by(&self, gravity: bool, ability: AbilityId) -> bool {
        typing::is_grounded(&GroundFacts {
            gravity,
            ingrain: self.ingrain,
            smack_down: self.smack_down,
            magnet_rise: self.magnet_rise,
            flying: self.has_type(Type::Flying),
            item: Some(self.item),
            levitate: Some(ability == a::LEVITATE),
        })
        .unwrap_or(true)
    }

    /// Its Speed in battle (Trick Room aside).
    pub fn speed(&self, scene: &Scene, tailwind: bool) -> u32 {
        let weather = scene.weather;
        let mut m = Chain::new();
        let sun = matches!(weather, Some(Weather::Sun | Weather::HarshSun));
        let rain = matches!(weather, Some(Weather::Rain | Weather::HeavyRain));
        match self.ability {
            a::CHLOROPHYLL if sun => m.by(8192),
            a::SWIFT_SWIM if rain => m.by(8192),
            a::SAND_RUSH if weather == Some(Weather::Sand) => m.by(8192),
            a::SLUSH_RUSH if weather == Some(Weather::Snow) => m.by(8192),
            a::SURGE_SURFER if scene.terrain == Some(Terrain::Electric) => m.by(8192),
            a::QUICK_FEET if self.statused() => m.by(6144),
            a::UNBURDEN if self.unburden && self.item.is_none() => m.by(8192),
            a::SLOW_START if self.slow_start => m.by(2048),
            _ => {}
        }
        if self.item == Some(i::CHOICE_SCARF) {
            m.by(6144);
        }
        if self.paradox == Some(SPE as u8) {
            m.by(6144);
        }
        if tailwind {
            m.by(8192);
        }
        let mut speed = m.apply(apply_stage(self.stats[SPE], self.boosts[SPE]) as u32);
        if self.status == StatusKind::Paralysis && self.ability != a::QUICK_FEET {
            speed = speed * 50 / 100;
        }
        speed.min(10000)
    }
}

/// What the formula reads of the field.
#[derive(Clone, Copy, Debug, Default)]
pub struct Scene {
    /// The weather in effect: `None` under Air Lock or Cloud Nine.
    pub weather: Option<Weather>,
    pub terrain: Option<Terrain>,
    pub gravity: bool,
    /// The defender's screens.
    pub reflect: bool,
    pub light_screen: bool,
    pub aurora_veil: bool,
    /// The attacker moves after the defender has acted (Analytic, Payback).
    pub last: bool,
    /// The defender has acted this turn, a switch aside (Payback).
    pub target_acted: bool,
    /// The two Speeds, for Gyro Ball and Electro Ball.
    pub speeds: (u32, u32),
    /// The last move that worked (Fusion Bolt, Fusion Flare).
    pub last_move: Option<MoveId>,
    /// Who else's ability reaches the field: none in singles.
    pub crit: bool,
}

/// A chain of 4096ths, rounded as `chainModify` does.
#[derive(Clone, Copy)]
struct Chain(u32);

impl Chain {
    const fn new() -> Chain {
        Chain(4096)
    }
    fn by(&mut self, m: u32) {
        self.0 = (self.0 * m + 2048) >> 12;
    }
    fn when(&mut self, cond: bool, m: u32) {
        if cond {
            self.by(m);
        }
    }
    fn apply(self, v: u32) -> u32 {
        modify(v, self.0)
    }
}

/// Why a move deals nothing, or what it deals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// A status move, or one whose damage isn't a formula.
    NoFormula,
    /// The target is immune, by its types or its ability.
    Immune,
    /// Damage per hit.
    Hit(Hit),
}

/// One hit's damage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The move's type and category as used.
    pub ty: Type,
    pub physical: bool,
    /// The sum of the type chart's exponents: -1 resisted, 1 super effective.
    pub type_mod: i8,
    /// How many times it can hit.
    pub hits: (u8, u8),
    fixed: bool,
    before: u32,
    stab: u32,
    burned: bool,
    last: u32,
}

impl Hit {
    fn fixed(ty: Type, physical: bool, damage: u32) -> Hit {
        Hit { ty, physical, type_mod: 0, hits: (1, 1), fixed: true, before: damage, stab: 4096, burned: false, last: 4096 }
    }

    /// The damage with the `n`th roll, 0 (85%) to 15 (100%).
    pub fn roll(&self, n: u32) -> u32 {
        if self.fixed {
            return self.before;
        }
        let mut d = self.before * (85 + n) / 100;
        d = modify(d, self.stab);
        if self.type_mod > 0 {
            d <<= self.type_mod;
        } else {
            d >>= -self.type_mod;
        }
        if self.burned {
            d = modify(d, 2048);
        }
        modify(d, self.last).max(1)
    }

    pub fn min(&self) -> u32 {
        self.roll(0)
    }

    pub fn max(&self) -> u32 {
        self.roll(15)
    }

    /// The hits to expect: 2 to 5 comes up 35, 35, 15 and 15 percent.
    pub fn mean_hits(&self) -> f32 {
        match self.hits {
            (2, 5) => 3.1,
            (lo, hi) => (lo + hi) as f32 / 2.0,
        }
    }
}

/// The move ignores the target's ability.
fn breaks_abilities(attacker: &Fighter, id: MoveId) -> bool {
    matches!(attacker.ability, a::MOLD_BREAKER | a::TERAVOLT | a::TURBOBLAZE)
        || matches!(id, mv::SUNSTEEL_STRIKE | mv::MOONGEIST_BEAM | mv::PHOTON_GEYSER)
}

/// The move always lands a critical hit.
pub fn always_crits(id: MoveId) -> bool {
    matches!(id, mv::FLOWER_TRICK | mv::FROST_BREATH | mv::SURGING_STRIKES | mv::WICKED_BLOW | mv::STORM_THROW)
}

/// The chance of a critical hit.
pub fn crit_chance(dex: &Dex, attacker: &Fighter, defender: &Fighter, id: MoveId) -> f32 {
    if matches!(defender.ability, a::SHELL_ARMOR | a::BATTLE_ARMOR) && !breaks_abilities(attacker, id) {
        return 0.0;
    }
    if always_crits(id) {
        return 1.0;
    }
    let mut ratio = dex.move_(id).crit_ratio as usize;
    ratio += usize::from(attacker.ability == a::SUPER_LUCK);
    ratio += usize::from(matches!(attacker.item, Some(i::SCOPE_LENS | i::RAZOR_CLAW)));
    ratio += 2 * usize::from(attacker.focused);
    [0.0, 1.0 / 24.0, 1.0 / 8.0, 1.0 / 2.0, 1.0][ratio.min(4)]
}

/// The type an item strengthens by 4915/4096.
fn boosted_type(dex: &Dex, item: ItemId) -> Option<Type> {
    if let Some(ty) = dex.item(item).plate {
        return Some(ty);
    }
    Some(match item {
        i::SILK_SCARF => Type::Normal,
        i::CHARCOAL => Type::Fire,
        i::MYSTIC_WATER => Type::Water,
        i::MAGNET => Type::Electric,
        i::MIRACLE_SEED => Type::Grass,
        i::NEVER_MELT_ICE => Type::Ice,
        i::BLACK_BELT => Type::Fighting,
        i::POISON_BARB => Type::Poison,
        i::SOFT_SAND => Type::Ground,
        i::SHARP_BEAK => Type::Flying,
        i::TWISTED_SPOON => Type::Psychic,
        i::SILVER_POWDER => Type::Bug,
        i::HARD_STONE => Type::Rock,
        i::SPELL_TAG => Type::Ghost,
        i::DRAGON_FANG => Type::Dragon,
        i::BLACK_GLASSES => Type::Dark,
        i::METAL_COAT => Type::Steel,
        i::FAIRY_FEATHER => Type::Fairy,
        _ => return None,
    })
}

/// The items made for one Pokémon: the species' number and the types they
/// strengthen.
fn signature_boost(item: ItemId, num: i16, ty: Type) -> bool {
    match item {
        i::ADAMANT_CRYSTAL | i::ADAMANT_ORB => num == 483 && matches!(ty, Type::Steel | Type::Dragon),
        i::LUSTROUS_GLOBE | i::LUSTROUS_ORB => num == 484 && matches!(ty, Type::Water | Type::Dragon),
        i::GRISEOUS_CORE | i::GRISEOUS_ORB => num == 487 && matches!(ty, Type::Ghost | Type::Dragon),
        i::SOUL_DEW => matches!(num, 380 | 381) && matches!(ty, Type::Psychic | Type::Dragon),
        i::WELLSPRING_MASK | i::HEARTHFLAME_MASK | i::CORNERSTONE_MASK => num == 1017,
        _ => false,
    }
}

/// An item its holder can't lose to Knock Off (which then gains nothing).
fn locked(dex: &Dex, item: ItemId, holder: SpeciesId) -> bool {
    let num = dex.species(holder).num;
    match item {
        i::BOOSTER_ENERGY => dex.species(holder).paradox,
        i::ADAMANT_CRYSTAL => num == 483,
        i::LUSTROUS_GLOBE => num == 484,
        i::GRISEOUS_CORE => num == 487,
        i::RUSTED_SWORD => num == 888,
        i::RUSTED_SHIELD => num == 889,
        i::WELLSPRING_MASK | i::HEARTHFLAME_MASK | i::CORNERSTONE_MASK => num == 1017,
        _ => num == 493 && dex.item(item).plate.is_some(),
    }
}

/// The defender's ability takes the move and nothing happens to it.
fn absorbs(ability: AbilityId, ty: Type, flags: MoveFlags) -> bool {
    match ability {
        a::VOLT_ABSORB | a::LIGHTNING_ROD | a::MOTOR_DRIVE => ty == Type::Electric,
        a::WATER_ABSORB | a::STORM_DRAIN | a::DRY_SKIN => ty == Type::Water,
        a::SAP_SIPPER => ty == Type::Grass,
        a::FLASH_FIRE | a::WELL_BAKED_BODY => ty == Type::Fire,
        a::EARTH_EATER => ty == Type::Ground,
        a::WIND_RIDER => flags.contains(MoveFlags::WIND),
        a::BULLETPROOF => flags.contains(MoveFlags::BULLET),
        a::SOUNDPROOF => flags.contains(MoveFlags::SOUND),
        _ => false,
    }
}

/// What `id` does when `attacker` uses it on `defender`: its `hit`th hit
/// (from 1; only Triple Axel and Triple Kick grow).
pub fn damage(dex: &Dex, attacker: &Fighter, defender: &Fighter, scene: &Scene, id: MoveId, hit: u8) -> Outcome {
    let data = dex.move_(id);
    if data.category == MoveCategory::Status || matches!(id, mv::COUNTER | mv::MIRROR_COAT | mv::METAL_BURST) {
        return Outcome::NoFormula;
    }
    let (at, df) = (attacker, defender);
    let breaks = breaks_abilities(at, id);
    let def_ability = if breaks && dex.ability(df.ability).flags.contains(AbilityFlags::BREAKABLE) {
        a::NO_ABILITY
    } else {
        df.ability
    };
    let weather = scene.weather;
    let terrain = scene.terrain;
    let at_grounded = at.grounded(scene.gravity);
    let df_grounded = df.grounded_by(scene.gravity, def_ability);
    let has = |flag| data.flags.contains(flag);

    // --- The move's type.
    let user = {
        let mut u = MoveUser::new(dex, at.species);
        u.types = at.types;
        u.tera = at.tera;
        u.item = Some(at.item);
        u.ability = AbilityFact::Known(Some(at.ability));
        u.grounded = Some(at_grounded);
        u.weather = Some(weather);
        u.terrain = terrain;
        u
    };
    let ty = typing::move_type(dex, id, &user).unwrap_or(data.ty);
    let own_ty = typing::own_move_type(dex, id, &user).ok().flatten().unwrap_or(data.ty);
    let converted = typing::ability_type(at.ability, dex, id, own_ty, at.tera.is_some()).is_some();

    // Protean and Libero make the user that type first.
    let mut changed = *at;
    if matches!(at.ability, a::PROTEAN | a::LIBERO)
        && !at.type_changed
        && at.tera.is_none()
        && !has(MoveFlags::FUTURE_MOVE)
        && id != mv::STRUGGLE
    {
        changed.types = [Some(ty), None, None];
        changed.own_types = changed.types;
    }
    // These two raise Special Attack before they hit.
    if matches!(id, mv::METEOR_BEAM | mv::ELECTRO_SHOT) && !at.charging {
        changed.boosts[SPA] = (at.boosts[SPA] + 1).min(6);
    }
    // A frozen user thaws first, and Guts goes with the ice.
    if at.status == StatusKind::Freeze && has(MoveFlags::DEFROST) {
        changed.status = StatusKind::None;
    }
    let at = &changed;

    // --- Its category.
    let boosted = |f: &Fighter, n: usize| apply_stage(f.stats[n], f.boosts[n]) as u32;
    let stronger_attack = || boosted(at, ATK) > boosted(at, SPA);
    let mut contact = has(MoveFlags::CONTACT);
    let physical = match id {
        mv::TERA_BLAST if at.tera.is_some() => stronger_attack(),
        mv::TERA_STARSTORM if at.species == s::TERAPAGOS_STELLAR => stronger_attack(),
        mv::PHOTON_GEYSER => stronger_attack(),
        mv::SHELL_SIDE_ARM => {
            let base = (2 * at.level as u32 / 5 + 2) * 90;
            let p = base * boosted(at, ATK) / boosted(df, DEF).max(1) / 50;
            let sp = base * boosted(at, SPA) / boosted(df, SPD).max(1) / 50;
            contact = p > sp;
            p > sp
        }
        _ => data.category == MoveCategory::Physical,
    };
    if at.item == Some(i::PUNCHING_GLOVE) && has(MoveFlags::PUNCH) || at.ability == a::LONG_REACH {
        contact = false;
    }

    // --- Immunity.
    let scrappy = matches!(at.ability, a::SCRAPPY | a::MINDS_EYE) && matches!(ty, Type::Normal | Type::Fighting);
    let typeless = id == mv::STRUGGLE;
    if !typeless {
        let type_immune = if ty == Type::Ground {
            !df_grounded
        } else {
            !scrappy && df.types.iter().flatten().any(|&t| ty.against(t) == Effectiveness::Immune)
        };
        if type_immune || absorbs(def_ability, ty, data.flags) {
            return Outcome::Immune;
        }
    }
    let priority = data.priority
        + i8::from(id == mv::GRASSY_GLIDE && terrain == Some(Terrain::Grassy) && at_grounded)
        + i8::from(at.ability == a::GALE_WINGS && ty == Type::Flying && at.hp == at.max_hp)
        + 3 * i8::from(at.ability == a::TRIAGE && has(MoveFlags::HEAL));
    if priority > 0
        && (terrain == Some(Terrain::Psychic) && df_grounded
            || matches!(def_ability, a::QUEENLY_MAJESTY | a::DAZZLING | a::ARMOR_TAIL))
    {
        return Outcome::Immune;
    }
    if id == mv::POLTERGEIST && df.item.is_none() {
        return Outcome::Immune;
    }

    // --- Damage that isn't a formula.
    let hp_damage = |d: u32| Outcome::Hit(Hit::fixed(ty, physical, d));
    match id {
        mv::SUPER_FANG | mv::RUINATION => return hp_damage((df.hp as u32 / 2).max(1)),
        mv::SEISMIC_TOSS | mv::NIGHT_SHADE => return hp_damage(at.level as u32),
        mv::FINAL_GAMBIT => return hp_damage(at.hp as u32),
        mv::ENDEAVOR if at.hp >= df.hp => return Outcome::Immune,
        mv::ENDEAVOR => return hp_damage((df.hp - at.hp) as u32),
        _ => {}
    }
    if df.face && (def_ability == a::DISGUISE || def_ability == a::ICE_FACE && physical) {
        return hp_damage(0);
    }

    // --- Type effectiveness.
    let mut type_mod: i8 = if typeless {
        0
    } else if typing::stellar_effective(ty, df.tera.is_some()) {
        1
    } else {
        df.types.iter().flatten().map(|&t| typing::type_mod(id, ty, t)).sum()
    };
    if def_ability == a::TERA_SHELL && df.hp >= df.max_hp && type_mod >= 0 {
        type_mod = -1;
    }

    // --- Base power.
    let base = match id {
        mv::WEATHER_BALL if weather.is_some() => 2 * data.base_power as u32,
        mv::TERRAIN_PULSE if terrain.is_some() && at_grounded => 2 * data.base_power as u32,
        _ => data.base_power as u32,
    };
    let doubled = |cond: bool| if cond { 2 * base } else { base };
    let (at_speed, df_speed) = scene.speeds;
    let power = match id {
        mv::ACROBATICS => doubled(at.item.is_none()),
        mv::ASSURANCE => doubled(df.hurt),
        mv::AVALANCHE => doubled(at.hurt),
        mv::BEAT_UP => 5 + dex.species(at.species).base_stats[pikapro_data::Stat::Atk] as u32 / 10,
        mv::DRAGON_ENERGY | mv::ERUPTION | mv::WATER_SPOUT => (base * at.hp as u32 / at.max_hp as u32).max(1),
        mv::HARD_PRESS | mv::CRUSH_GRIP => {
            let max = if id == mv::CRUSH_GRIP { 120 } else { 100 };
            let ratio = df.hp as u32 * 4096 / df.max_hp as u32;
            ((max * (100 * ratio) + 2047) / 4096 / 100).max(1)
        }
        mv::ELECTRO_BALL => {
            [40, 60, 80, 120, 150][if df_speed == 0 { 0 } else { (at_speed / df_speed).min(4) as usize }]
        }
        mv::GYRO_BALL if at_speed == 0 => 1,
        mv::GYRO_BALL => (25 * df_speed / at_speed + 1).min(150),
        mv::FLAIL | mv::REVERSAL => match (at.hp as u32 * 48 / at.max_hp as u32).max(1) {
            0..2 => 200,
            2..5 => 150,
            5..10 => 100,
            10..17 => 80,
            17..33 => 40,
            _ => 20,
        },
        mv::GRASS_KNOT | mv::LOW_KICK => match weight(dex, df, def_ability) {
            2000.. => 120,
            1000.. => 100,
            500.. => 80,
            250.. => 60,
            100.. => 40,
            _ => 20,
        },
        mv::HEAT_CRASH | mv::HEAVY_SLAM => {
            match weight(dex, at, at.ability) / weight(dex, df, def_ability) {
                5.. => 120,
                4 => 100,
                3 => 80,
                2 => 60,
                _ => 40,
            }
        }
        mv::HEX | mv::INFERNAL_PARADE => doubled(df.statused() || df.ability == a::COMATOSE),
        mv::LAST_RESPECTS => 50 + 50 * at.fainted as u32,
        mv::PAYBACK => doubled(scene.target_acted && scene.last),
        mv::STORED_POWER | mv::POWER_TRIP => {
            base + 20 * at.boosts.iter().map(|&b| b.max(0) as u32).sum::<u32>()
        }
        mv::RAGE_FIST => (50 + 50 * at.times_hit as u32).min(350),
        mv::RISING_VOLTAGE => doubled(terrain == Some(Terrain::Electric) && df_grounded),
        mv::STOMPING_TANTRUM | mv::TEMPER_FLARE => doubled(at.last_failed),
        mv::TERA_BLAST if at.tera == Some(Type::Stellar) => 100,
        mv::TRIPLE_AXEL => 20 * hit as u32,
        mv::TRIPLE_KICK => 10 * hit as u32,
        _ => base,
    };
    if power == 0 {
        return Outcome::NoFormula;
    }
    let crit = (scene.crit || always_crits(id)) && !matches!(def_ability, a::SHELL_ARMOR | a::BATTLE_ARMOR);

    // --- What changes the base power, the highest priority first.
    let mut m = Chain::new();
    match at.ability {
        a::TECHNICIAN => m.when(power <= 60, 6144),
        a::AERILATE | a::GALVANIZE | a::PIXILATE | a::REFRIGERATE | a::NORMALIZE | a::DRAGONIZE => {
            m.when(converted, 4915)
        }
        a::IRON_FIST => m.when(has(MoveFlags::PUNCH), 4915),
        a::RECKLESS => m.when(data.recoil.is_some() || data.unmodelled.contains(&"hasCrashDamage"), 4915),
        a::ANALYTIC => m.when(scene.last, 5325),
        a::SAND_FORCE => {
            m.when(weather == Some(Weather::Sand) && matches!(ty, Type::Rock | Type::Ground | Type::Steel), 5325)
        }
        a::SHEER_FORCE => m.when(sheer(dex, id), 5325),
        a::TOUGH_CLAWS => m.when(contact, 5325),
        a::SUPREME_OVERLORD if at.fallen > 0 => {
            m.by([4096, 4506, 4915, 5325, 5734, 6144][at.fallen.min(5) as usize]);
        }
        _ => {}
    }
    if at.item == Some(i::PUNCHING_GLOVE) {
        m.when(has(MoveFlags::PUNCH), 4506);
    }
    match at.ability {
        a::SHARPNESS => m.when(has(MoveFlags::SLICING), 6144),
        a::MEGA_LAUNCHER => m.when(has(MoveFlags::PULSE), 6144),
        a::STRONG_JAW => m.when(has(MoveFlags::BITE), 6144),
        a::TOXIC_BOOST => m.when(physical && at.poisoned(), 6144),
        a::FLARE_BOOST => m.when(!physical && at.status == StatusKind::Burn, 6144),
        a::STEELY_SPIRIT => m.when(ty == Type::Steel, 6144),
        _ => {}
    }
    m.when(def_ability == a::DRY_SKIN && ty == Type::Fire, 5120);
    if let Some(item) = at.item {
        m.when(item == i::MUSCLE_BAND && physical || item == i::WISE_GLASSES && !physical, 4505);
        let num = dex.species(at.species).num;
        m.when(boosted_type(dex, item) == Some(ty) || signature_boost(item, num, ty), 4915);
    }
    m.when(at.charge && ty == Type::Electric, 8192);
    m.when(at.ability == a::PUNK_ROCK && has(MoveFlags::SOUND), 5325);
    match terrain {
        Some(Terrain::Electric) => m.when(ty == Type::Electric && at_grounded, 5325),
        Some(Terrain::Psychic) => m.when(ty == Type::Psychic && at_grounded, 5325),
        Some(Terrain::Grassy) => {
            if matches!(id, mv::EARTHQUAKE | mv::BULLDOZE) && df_grounded {
                m.by(2048);
            } else {
                m.when(ty == Type::Grass && at_grounded, 5325);
            }
        }
        Some(Terrain::Misty) => m.when(ty == Type::Dragon && df_grounded, 2048),
        None => {}
    }
    match id {
        mv::BARB_BARRAGE | mv::VENOSHOCK => m.when(df.poisoned(), 8192),
        mv::BRINE => m.when(df.hp as u32 * 2 <= df.max_hp as u32, 8192),
        mv::COLLISION_COURSE | mv::ELECTRO_DRIFT => m.when(type_mod > 0, 5461),
        mv::FACADE => m.when(!matches!(at.status, StatusKind::None | StatusKind::Sleep), 8192),
        mv::FUSION_BOLT => m.when(scene.last_move == Some(mv::FUSION_FLARE), 8192),
        mv::FUSION_FLARE => m.when(scene.last_move == Some(mv::FUSION_BOLT), 8192),
        mv::SOLAR_BEAM | mv::SOLAR_BLADE => {
            let dim = [Weather::Rain, Weather::HeavyRain, Weather::Sand, Weather::Snow].map(Some);
            m.when(dim.contains(&weather), 2048);
        }
        mv::GRAV_APPLE => m.when(scene.gravity, 6144),
        mv::LASH_OUT => m.when(at.lowered, 8192),
        mv::PSYBLADE => m.when(terrain == Some(Terrain::Electric), 6144),
        mv::EXPANDING_FORCE => m.when(terrain == Some(Terrain::Psychic) && at_grounded, 6144),
        mv::MISTY_EXPLOSION => m.when(terrain == Some(Terrain::Misty) && at_grounded, 6144),
        mv::KNOCK_OFF => {
            m.when(df.item.is_some_and(|it| !locked(dex, it, df.species)), 6144);
        }
        _ => {}
    }
    let mut power = m.apply(power).max(1);
    // A weak move of the Tera type counts as 60.
    let variable = (data.base_power == 0 || data.base_power == 150) && data.unmodelled.contains(&"basePowerCallback");
    let floor_type = match at.tera {
        Some(Type::Stellar) => at.stellar_used & 1 << ty as u32 == 0,
        Some(_) => at.has_type(ty),
        None => false,
    };
    if floor_type && power < 60 && data.priority <= 0 && data.multihit.is_none() && !variable {
        power = 60;
    }

    // --- Attack.
    let offense = if id == mv::FOUL_PLAY { df } else { at };
    let atk_stat = match id {
        mv::BODY_PRESS => DEF,
        _ if physical => ATK,
        _ => SPA,
    };
    let mut stage = offense.boosts[atk_stat];
    if crit {
        stage = stage.max(0);
    }
    if def_ability == a::UNAWARE {
        stage = 0;
    }
    let mut attack = apply_stage(offense.stats[atk_stat], stage) as u32;
    let mut m = Chain::new();
    if def_ability == a::THICK_FAT {
        m.when(matches!(ty, Type::Fire | Type::Ice), 2048);
    }
    let low = 3 * at.hp as u32 <= at.max_hp as u32;
    match at.ability {
        a::HUGE_POWER | a::PURE_POWER => m.when(physical, 8192),
        a::HUSTLE if physical => attack = modify(attack, 6144),
        a::GUTS => m.when(physical && at.statused(), 6144),
        a::BLAZE => m.when(low && ty == Type::Fire, 6144),
        a::OVERGROW => m.when(low && ty == Type::Grass, 6144),
        a::TORRENT => m.when(low && ty == Type::Water, 6144),
        a::SWARM => m.when(low && ty == Type::Bug, 6144),
        a::DRAGONS_MAW => m.when(ty == Type::Dragon, 6144),
        a::STEELWORKER => m.when(ty == Type::Steel, 6144),
        a::ROCKY_PAYLOAD => m.when(ty == Type::Rock, 6144),
        a::TRANSISTOR => m.when(ty == Type::Electric, 5325),
        a::DEFEATIST => m.when(2 * at.hp as u32 <= at.max_hp as u32, 2048),
        a::STAKEOUT => m.when(df.just_in, 8192),
        a::GORILLA_TACTICS => m.when(physical, 6144),
        a::WATER_BUBBLE => m.when(ty == Type::Water, 8192),
        a::SOLAR_POWER => m.when(!physical && matches!(weather, Some(Weather::Sun | Weather::HarshSun)), 6144),
        a::ORICHALCUM_PULSE => m.when(physical && matches!(weather, Some(Weather::Sun | Weather::HarshSun)), 5461),
        a::HADRON_ENGINE => m.when(!physical && terrain == Some(Terrain::Electric), 5461),
        a::SLOW_START => m.when(physical && at.slow_start, 2048),
        _ => {}
    }
    match def_ability {
        a::WATER_BUBBLE | a::HEATPROOF => m.when(ty == Type::Fire, 2048),
        a::PURIFYING_SALT => m.when(ty == Type::Ghost, 2048),
        _ => {}
    }
    m.when(at.flash_fire && ty == Type::Fire && at.ability == a::FLASH_FIRE, 6144);
    m.when(at.paradox == Some(if physical { ATK } else { SPA } as u8), 5325);
    m.when(at.item == Some(i::LIGHT_BALL) && dex.species(at.species).base_species == s::PIKACHU, 8192);
    m.when(at.item == Some(i::CHOICE_BAND) && physical || at.item == Some(i::CHOICE_SPECS) && !physical, 6144);
    let ruin = if physical { a::TABLETS_OF_RUIN } else { a::VESSEL_OF_RUIN };
    m.when(def_ability == ruin && at.ability != ruin, 3072);
    let attack = m.apply(attack);

    // --- Defense.
    let hits_def = physical || matches!(id, mv::PSYSHOCK | mv::PSYSTRIKE | mv::SECRET_SWORD);
    let def_stat = if hits_def { DEF } else { SPD };
    let mut stage = df.boosts[def_stat];
    if crit {
        stage = stage.min(0);
    }
    if matches!(id, mv::SACRED_SWORD | mv::DARKEST_LARIAT) || at.ability == a::UNAWARE {
        stage = 0;
    }
    let mut defense = apply_stage(df.stats[def_stat], stage) as u32;
    if hits_def && weather == Some(Weather::Snow) && df.has_type(Type::Ice)
        || !hits_def && weather == Some(Weather::Sand) && df.has_type(Type::Rock)
    {
        defense = modify(defense, 6144);
    }
    let mut m = Chain::new();
    if hits_def {
        m.when(def_ability == a::FUR_COAT, 8192);
        m.when(def_ability == a::MARVEL_SCALE && df.statused(), 6144);
        m.when(def_ability == a::GRASS_PELT && terrain == Some(Terrain::Grassy), 6144);
    }
    m.when(df.paradox == Some(def_stat as u8), 5325);
    m.when(df.item == Some(i::EVIOLITE) && dex.species(df.species).nfe, 6144);
    m.when(df.item == Some(i::ASSAULT_VEST) && !hits_def, 6144);
    let ruin = if hits_def { a::SWORD_OF_RUIN } else { a::BEADS_OF_RUIN };
    m.when(at.ability == ruin && df.ability != ruin, 3072);
    let defense = m.apply(defense).max(1);

    // --- The formula.
    let mut d = (2 * at.level as u32 / 5 + 2) * power * attack / defense / 50 + 2;
    let mut m = Chain::new();
    match weather {
        Some(Weather::Sun) if id == mv::HYDRO_STEAM => m.by(6144),
        Some(Weather::Sun) => match ty {
            Type::Fire => m.by(6144),
            Type::Water => m.by(2048),
            _ => {}
        },
        Some(Weather::Rain) => match ty {
            Type::Water => m.by(6144),
            Type::Fire => m.by(2048),
            _ => {}
        },
        _ => {}
    }
    d = m.apply(d);
    if crit {
        d = d * 3 / 2;
    }

    // --- STAB.
    let own = !typeless && (at.has_type(ty) || at.own_types.contains(&Some(ty)));
    let stab = match at.tera {
        _ if typeless || ty == Type::Unknown => 4096,
        Some(Type::Stellar) => match (at.stellar_used & 1 << ty as u32 == 0, own) {
            (true, true) => 8192,
            (true, false) => 4915,
            (false, true) => 6144,
            (false, false) => 4096,
        },
        tera => {
            let twice = tera == Some(ty) && at.own_types.contains(&Some(ty));
            match (at.ability == a::ADAPTABILITY && at.has_type(ty), twice, own) {
                (true, true, _) => 9216,
                (true, false, _) | (false, true, _) => 8192,
                (false, false, true) => 6144,
                _ => 4096,
            }
        }
    };

    // --- The last modifiers.
    let mut m = Chain::new();
    match at.ability {
        a::TINTED_LENS => m.when(type_mod < 0, 8192),
        a::SNIPER => m.when(crit, 6144),
        a::NEUROFORCE => m.when(type_mod > 0, 5120),
        _ => {}
    }
    match def_ability {
        a::MULTISCALE | a::SHADOW_SHIELD => m.when(df.hp >= df.max_hp, 2048),
        a::FILTER | a::SOLID_ROCK | a::PRISM_ARMOR => m.when(type_mod > 0, 3072),
        a::FLUFFY => {
            m.when(ty == Type::Fire && !contact, 8192);
            m.when(ty != Type::Fire && contact, 2048);
        }
        a::PUNK_ROCK => m.when(has(MoveFlags::SOUND), 2048),
        a::ICE_SCALES => m.when(!physical, 2048),
        _ => {}
    }
    m.when(df.minimized && has(MoveFlags::MINIMIZE), 8192);
    m.when(df.glaive_rush, 8192);
    let screen = scene.aurora_veil || if physical { scene.reflect } else { scene.light_screen };
    let breaks_screens = matches!(id, mv::BRICK_BREAK | mv::PSYCHIC_FANGS | mv::RAGING_BULL);
    m.when(screen && !crit && at.ability != a::INFILTRATOR && !breaks_screens, 2048);
    m.when(at.item == Some(i::LIFE_ORB), 5324);
    m.when(at.item == Some(i::EXPERT_BELT) && type_mod > 0, 4915);

    let hits = match data.multihit {
        Some((lo, hi)) if at.ability == a::SKILL_LINK => (hi.max(lo), hi),
        Some((2, 5)) if at.item == Some(i::LOADED_DICE) => (4, 5),
        Some(h) => h,
        None => (1, 1),
    };
    let burned = at.status == StatusKind::Burn && physical && at.ability != a::GUTS && id != mv::FACADE;
    Outcome::Hit(Hit { ty, physical, type_mod, hits, fixed: false, before: d, stab, burned, last: m.0 })
}

/// Weight in hectograms.
fn weight(dex: &Dex, f: &Fighter, ability: AbilityId) -> u32 {
    let w = dex.species(f.species).weight_hg as u32;
    let w = match ability {
        a::HEAVY_METAL => 2 * w,
        a::LIGHT_METAL => w / 2,
        _ => w,
    };
    if f.item == Some(i::FLOAT_STONE) { (w / 2).max(1) } else { w.max(1) }
}

/// Sheer Force strengthens the move.
fn sheer(dex: &Dex, id: MoveId) -> bool {
    let data = dex.move_(id);
    !data.secondaries.is_empty() || data.unmodelled.contains(&"hasSheerForceBoost")
}
