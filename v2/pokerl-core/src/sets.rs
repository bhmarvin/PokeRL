//! What a Pokémon of random battles can be carrying: every set the team
//! generator makes, counted, and what is left of them once some of it has
//! been seen.
//!
//! The counts come from generating many teams, so they follow the
//! generator's real odds (roles, move pairs, items that depend on the
//! moves) and not each fact on its own.

use std::collections::HashMap;
use std::sync::OnceLock;

use pikapro::Format;
use pikapro_data::gen9::items as i;
use pikapro_data::{AbilityId, Dex, ItemId, MoveId, SpeciesId, Type};
use pikapro_teams::{Mode, TeamGenerator};

/// Teams generated for [`SetTable::shared`].
pub const TEAMS: u64 = 60_000;
/// Moves a [`Belief`] keeps.
pub const LIKELY: usize = 8;

/// One set, as indices into its species' lists.
#[derive(Clone, Copy, Debug)]
struct Row {
    moves: u64,
    ability: u8,
    item: u8,
    count: f32,
}

/// One species' sets.
#[derive(Clone, Debug, Default)]
struct Sets {
    level: u8,
    moves: Vec<MoveId>,
    abilities: Vec<AbilityId>,
    items: Vec<Option<ItemId>>,
    rows: Vec<Row>,
    tera: [f32; Type::COUNT + 1],
}

/// Every random-battle set, by species.
#[derive(Debug)]
pub struct SetTable {
    species: Vec<Option<Box<Sets>>>,
}

/// What is known or likely about one Pokémon's set.
#[derive(Clone, Copy, Debug, Default)]
pub struct Belief {
    /// The species has sets here, and one of them fits what was seen.
    pub fits: bool,
    /// How many different sets still fit.
    pub sets: u32,
    /// The likeliest moves and their chances, the likeliest first.
    pub moves: [(MoveId, f32); LIKELY],
    pub move_count: usize,
    /// The likeliest item (`None`: none) and its chance.
    pub item: (Option<ItemId>, f32),
    pub ability: (AbilityId, f32),
    /// The chance of a Choice Scarf, and of Heavy-Duty Boots.
    pub scarf: f32,
    pub boots: f32,
}

fn index<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

impl SetTable {
    /// Counts the sets of `teams` generated teams.
    pub fn new(format: &Format, teams: u64) -> SetTable {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
        let dex = format.dex;
        type Key = (SpeciesId, [MoveId; 4], AbilityId, Option<ItemId>);
        let parts: Vec<(HashMap<Key, u32>, HashMap<(SpeciesId, u8), u32>, HashMap<SpeciesId, u8>)> =
            std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads)
                    .map(|t| {
                        scope.spawn(move || {
                            let g = TeamGenerator::new(format, Mode::Sets).expect("a random format");
                            let (mut sets, mut tera, mut levels) = (HashMap::new(), HashMap::new(), HashMap::new());
                            // Far from the seeds that battles use.
                            for seed in (0..teams).filter(|s| s % threads == t) {
                                let Ok(team) = g.team(seed + (1 << 40)) else { continue };
                                for s in &team.sets {
                                    let mut moves = [MoveId(u16::MAX); 4];
                                    for (to, &m) in moves.iter_mut().zip(&s.moves) {
                                        *to = m;
                                    }
                                    moves.sort_by_key(|m| m.0);
                                    *sets.entry((s.species, moves, s.ability, s.item)).or_default() += 1;
                                    if let Some(t) = s.tera_type {
                                        *tera.entry((s.species, t as u8)).or_default() += 1;
                                    }
                                    levels.insert(s.species, s.level);
                                }
                            }
                            (sets, tera, levels)
                        })
                    })
                    .collect();
                workers.into_iter().map(|w| w.join().expect("a worker")).collect()
            });
        let mut all: HashMap<Key, u32> = HashMap::new();
        let mut table = SetTable { species: vec![None; dex.species.len()] };
        for (sets, tera, levels) in parts {
            for (k, n) in sets {
                *all.entry(k).or_default() += n;
            }
            for (s, level) in levels {
                table.species[s.0 as usize].get_or_insert_default().level = level;
            }
            for ((s, t), n) in tera {
                table.species[s.0 as usize].get_or_insert_default().tera[t as usize] += n as f32;
            }
        }
        // In a fixed order, so the same table comes out every time.
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort_by_key(|((s, m, a, i), n)| (s.0, std::cmp::Reverse(*n), m.map(|m| m.0), a.0, i.map(|i| i.0)));
        for ((s, moves, ability, item), n) in all {
            let sets = table.species[s.0 as usize].get_or_insert_default();
            let mut mask = 0;
            for m in moves.into_iter().filter(|m| m.0 != u16::MAX) {
                let k = index(&mut sets.moves, m);
                assert!(k < 64, "too many moves for one species");
                mask |= 1 << k;
            }
            let ability = index(&mut sets.abilities, ability) as u8;
            let item = index(&mut sets.items, item) as u8;
            sets.rows.push(Row { moves: mask, ability, item, count: n as f32 });
        }
        for s in table.species.iter_mut().flatten() {
            let total: f32 = s.tera.iter().sum();
            s.tera.iter_mut().for_each(|t| *t /= total.max(1.0));
        }
        table
    }

    /// The table of Gen 9 random battles, made on first use (a few
    /// seconds) and kept.
    pub fn shared() -> &'static SetTable {
        static TABLE: OnceLock<SetTable> = OnceLock::new();
        TABLE.get_or_init(|| SetTable::new(&Format::gen9_random_battle(), TEAMS))
    }

    fn sets(&self, dex: &Dex, species: SpeciesId) -> Option<&Sets> {
        let at = |s: SpeciesId| self.species.get(s.0 as usize)?.as_deref();
        at(species).or_else(|| at(dex.species(species).base_species))
    }

    /// How often the species' sets have each Tera type.
    pub fn tera(&self, dex: &Dex, species: SpeciesId) -> Option<&[f32; Type::COUNT + 1]> {
        self.sets(dex, species).map(|s| &s.tera)
    }

    /// Different sets in the table.
    pub fn len(&self) -> usize {
        self.species.iter().flatten().map(|s| s.rows.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// What `species` may carry, having shown `moves`, `ability` and `item`
    /// (`None` while unknown). What no set explains is left out of account:
    /// first the item (it may be another's), then the ability, then the
    /// moves.
    pub fn belief(
        &self,
        dex: &Dex,
        species: SpeciesId,
        moves: impl Iterator<Item = MoveId>,
        ability: Option<AbilityId>,
        item: Option<Option<ItemId>>,
    ) -> Belief {
        let Some(sets) = self.sets(dex, species) else { return Belief::default() };
        let mut seen = 0u64;
        let mut strange = false;
        for m in moves {
            match sets.moves.iter().position(|&x| x == m) {
                Some(k) => seen |= 1 << k,
                None => strange = true,
            }
        }
        let find = |x: Option<u8>| x.unwrap_or(u8::MAX);
        let ability = ability.map(|a| find(sets.abilities.iter().position(|&x| x == a).map(|k| k as u8)));
        let item = item.map(|i| find(sets.items.iter().position(|&x| x == i).map(|k| k as u8)));
        let tries = [(seen, ability, item), (seen, ability, None), (seen, None, None), (0, None, None)];
        for (n, (seen, ability, item)) in tries.into_iter().enumerate() {
            let mut b = sets.count(seen, ability, item);
            if b.sets > 0 {
                b.fits = n == 0 && !strange;
                return b;
            }
        }
        Belief::default()
    }
}

impl Sets {
    fn count(&self, seen: u64, ability: Option<u8>, item: Option<u8>) -> Belief {
        let (mut moves, mut items, mut abilities) = ([0f32; 64], [0f32; 32], [0f32; 8]);
        let (mut total, mut n) = (0f32, 0);
        for r in &self.rows {
            if r.moves & seen != seen || ability.is_some_and(|a| a != r.ability) || item.is_some_and(|i| i != r.item) {
                continue;
            }
            n += 1;
            total += r.count;
            items[r.item as usize & 31] += r.count;
            abilities[r.ability as usize & 7] += r.count;
            let mut left = r.moves;
            while left != 0 {
                moves[left.trailing_zeros() as usize] += r.count;
                left &= left - 1;
            }
        }
        if n == 0 {
            return Belief::default();
        }
        let best = |v: &[f32]| v.iter().enumerate().fold((0, 0f32), |b, (k, &x)| if x > b.1 { (k, x) } else { b });
        let (it, it_n) = best(&items);
        let (ab, ab_n) = best(&abilities);
        let chance = |x: ItemId| {
            self.items.iter().position(|&y| y == Some(x)).map_or(0.0, |k| items[k & 31] / total)
        };
        let mut b = Belief {
            fits: true,
            sets: n,
            item: (self.items[it], it_n / total),
            ability: (self.abilities[ab], ab_n / total),
            scarf: chance(i::CHOICE_SCARF),
            boots: chance(i::HEAVY_DUTY_BOOTS),
            ..Belief::default()
        };
        for slot in &mut b.moves {
            let (k, x) = best(&moves[..self.moves.len()]);
            if x == 0.0 {
                break;
            }
            *slot = (self.moves[k], x / total);
            moves[k] = 0.0;
            b.move_count += 1;
        }
        b
    }
}
