//! How well the set table guesses what the foe is hiding: at every decision
//! of random battles, for each foe Pokémon seen so far, what it still hides
//! is compared with the guess.
//!
//! `belief_check [battles] [first seed]`

use pikapro::{Battle, BattleOptions, BattleRng, Format, Seed, SideId};
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{AbilityState, HpReport, ItemState, PublicTracker, ViewConfig};
use pokerl_core::sets::{SetTable, TEAMS};

#[derive(Default, Clone, Copy)]
struct Score {
    n: f64,
    moves_hidden: f64,
    moves_right: f64,
    item: f64,
    item_n: f64,
    ability: f64,
    ability_n: f64,
    unfit: f64,
    sets: f64,
    log: f64,
    squares: f64,
    squares_n: f64,
}

fn main() {
    let arg = |k, d| std::env::args().nth(k).and_then(|s| s.parse::<u64>().ok()).unwrap_or(d);
    let (n, first) = (arg(1, 500), arg(2, 1));
    let format = Format::gen9_random_battle();
    let dex = format.dex;
    let start = std::time::Instant::now();
    let table = SetTable::new(&format, TEAMS);
    println!("{} different sets from {TEAMS} teams in {:.1?}", table.len(), start.elapsed());
    let g = TeamGenerator::new(&format, Mode::Sets).unwrap();
    let mut by_seen = [Score::default(); 5];
    for seed in first..first + n {
        let teams = [g.team(2 * seed).unwrap(), g.team(2 * seed + 1).unwrap()];
        let mut b = Battle::new(format.clone(), teams.clone(), BattleOptions::new(Seed::fast(seed))).unwrap();
        let mut public = PublicTracker::new(ViewConfig::new(&format).with_hp(HpReport::Percent));
        let mut rng = BattleRng::new(Seed::fast(!seed));
        for _ in 0..400 {
            for e in b.drain_events() {
                public.apply(&e);
            }
            if b.result().is_some() {
                break;
            }
            for side in SideId::BOTH {
                for m in public.side(side).mons.iter() {
                    let set = |s: &&pikapro::PokemonSet| {
                        dex.species(s.species).base_species == dex.species(m.details_species).base_species
                    };
                    let Some(truth) = teams[side.index()].sets.iter().find(set) else { continue };
                    let ability = match m.base_ability {
                        AbilityState::Known(a) => Some(a),
                        AbilityState::Unknown => None,
                    };
                    let item = match m.item {
                        ItemState::Known(i) | ItemState::Gone { item: Some(i), .. } => Some(Some(i)),
                        _ => None,
                    };
                    let seen = m.moves.iter().map(|m| m.id).filter(|m| truth.moves.contains(m));
                    let k = seen.clone().count();
                    let b = table.belief(dex, m.details_species, seen.clone(), ability, item);
                    let s = &mut by_seen[k];
                    s.n += 1.0;
                    s.unfit += f64::from(u8::from(!b.fits));
                    s.sets += f64::from(b.sets);
                    if item.is_none() {
                        s.item_n += 1.0;
                        s.item += f64::from(u8::from(b.item.0 == truth.item));
                    }
                    if ability.is_none() {
                        s.ability_n += 1.0;
                        s.ability += f64::from(u8::from(b.ability.0 == truth.ability));
                    }
                    let hidden = truth.moves.len() - k;
                    let guess: Vec<_> = b.moves[..b.move_count].iter().filter(|m| !seen.clone().any(|x| x == m.0)).collect();
                    s.moves_hidden += hidden as f64;
                    s.moves_right += guess.iter().take(hidden).filter(|m| truth.moves.contains(&m.0)).count() as f64;
                    for (m, p) in guess {
                        let hit = f64::from(u8::from(truth.moves.contains(m)));
                        s.squares += (hit - f64::from(*p)).powi(2);
                        s.squares_n += 1.0;
                        s.log += hit - f64::from(*p);
                    }
                }
            }
            for s in SideId::BOTH {
                let l = b.legal_actions(s);
                if !l.is_waiting() {
                    let c = l.sample(&mut rng);
                    b.submit(s, c).unwrap();
                }
            }
        }
    }
    println!("moves seen | cases | sets left | hidden moves right | item right | ability right | no set fits | chance minus truth");
    for (k, s) in by_seen.iter().enumerate() {
        println!(
            "{k} | {} | {:.1} | {:.1}% | {:.1}% | {:.1}% | {:.2}% | {:+.3}",
            s.n,
            s.sets / s.n,
            100.0 * s.moves_right / s.moves_hidden.max(1.0),
            100.0 * s.item / s.item_n.max(1.0),
            100.0 * s.ability / s.ability_n.max(1.0),
            100.0 * s.unfit / s.n,
            -s.log / s.squares_n.max(1.0),
        );
    }
}
