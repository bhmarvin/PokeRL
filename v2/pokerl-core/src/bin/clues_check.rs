//! How much the [`Clues`](pokerl_core::clues::Clues) add to guessing what a
//! foe hides: at every decision of battles between built-in bots, for each
//! foe Pokémon still standing, the sets that fit what it has shown are
//! compared with the truth, all alike and then weighed by the clues.
//!
//! `clues_check [battles] [first seed]`, with `SHOW=<n>` to print the first
//! events that spoke against the truth.

use pikapro::{Battle, BattleEvent, BattleOptions, BattleRng, Choice, Format, Seed, SideId, SlotAction};
use pikapro_rl::env::shown;
use pikapro_rl::session::policy_by_name;
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{AbilityState, HpReport, ItemState, OwnOverlay, OwnTeam, PlayerView, PublicTracker, ViewConfig};
use pokerl_core::clues::{Clues, Kind};
use pokerl_core::ledger::Ledger;
use pokerl_core::worlds::SetPool;

/// Right at the first guess, the chance given to the truth, and the log of it.
#[derive(Default, Clone, Copy)]
struct Score([f64; 3]);

impl Score {
    /// `list`: what each set says, its weight, and whether that's the truth.
    fn add<T: PartialEq + Copy>(&mut self, list: impl Iterator<Item = (T, f32)>, truth: T) {
        let mut sums: Vec<(T, f32)> = Vec::new();
        for (x, w) in list {
            match sums.iter_mut().find(|s| s.0 == x) {
                Some(s) => s.1 += w,
                None => sums.push((x, w)),
            }
        }
        let all: f32 = sums.iter().map(|s| s.1).sum();
        let Some(best) = sums.iter().max_by(|x, y| x.1.total_cmp(&y.1)) else { return };
        let p = sums.iter().find(|s| s.0 == truth).map_or(0.0, |s| s.1 / all);
        self.0[0] += f64::from(u8::from(best.0 == truth));
        self.0[1] += f64::from(p);
        self.0[2] += f64::from(p.max(0.001)).ln();
    }
}

/// An event with the moves, items and abilities named.
fn readable(dex: &pikapro_data::Dex, e: &BattleEvent) -> String {
    let mut text = format!("{e:?}");
    let name = |kind: &str, n: u16| match kind {
        "MoveId(" => dex.move_(pikapro_data::MoveId(n)).name,
        "ItemId(" => dex.item(pikapro_data::ItemId(n)).name,
        "AbilityId(" => dex.ability(pikapro_data::AbilityId(n)).name,
        _ => dex.species(pikapro_data::SpeciesId(n)).name,
    };
    for kind in ["MoveId(", "ItemId(", "AbilityId(", "SpeciesId("] {
        while let Some(from) = text.find(kind) {
            let to = from + text[from..].find(')').expect("it closes");
            let n = text[from + kind.len()..to].parse().expect("a number");
            text.replace_range(from..=to, name(kind, n));
        }
    }
    text
}

fn main() {
    let arg = |k, d| std::env::args().nth(k).and_then(|s| s.parse::<u64>().ok()).unwrap_or(d);
    let (n, first) = (arg(1, 300), arg(2, 8_000_000));
    let mut show: u32 = std::env::var("SHOW").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let format = Format::gen9_random_battle();
    let dex = format.dex;
    let pool = SetPool::shared();
    let generator = TeamGenerator::new(&format, Mode::Sets).expect("a random format");
    let policy = policy_by_name("simple_heuristics").expect("it exists");
    // Items, abilities and whole sets; by turns the foe has been on the
    // field: 0 to 1, 2 to 3, 4 and more; alike and weighed.
    let mut scores = [[[Score::default(); 2]; 3]; 3];
    let mut counts = [[0u64; 3]; 3];
    let (mut read, mut puzzles, mut against) = (0u64, 0u64, 0u64);
    // The same two in battles where nobody brings a Zoroark.
    let mut plain = (0u64, 0u64);
    for seed in first..first + n {
        let so_far = (puzzles, against);
        let teams = [generator.team(2 * seed).unwrap(), generator.team(2 * seed + 1).unwrap()];
        let mut b = Battle::new(format.clone(), teams.clone(), BattleOptions::new(Seed::fast(seed))).unwrap();
        let mut public = PublicTracker::new(ViewConfig::new(&format).with_hp(HpReport::Percent));
        let mut ledger = Ledger::new();
        let mut clues = SideId::BOTH.map(|s| Clues::new(&format, s, &teams[s.index()]));
        let mut own = [OwnOverlay::default(); 2];
        let mut own_team = SideId::BOTH.map(|s| OwnTeam::from_team(&teams[s.index()], &format));
        let mut rng = [0, 1].map(|k| BattleRng::new(Seed::fast(seed * 2 + k)));
        let mut turns = [[0u32; 6]; 2];
        for _ in 0..600 {
            let events: Vec<BattleEvent> = b.drain_events().collect();
            for (at, e) in events.iter().enumerate() {
                for me in SideId::BOTH {
                    let c = &mut clues[me.index()];
                    let fit = |c: &Clues, public: &PublicTracker| -> Option<(u8, f32, Kind)> {
                        let (row, m) = public.side(me.foe()).active(0)?;
                        let home = pool.home(dex, m.details_species)?;
                        let truth = teams[me.foe().index()].sets.iter().find(|s| pool.home(dex, s.species) == Some(home))?;
                        let kind = Kind::of(&format, truth);
                        let k = pool.kinds(home).iter().position(|x| *x == kind)?;
                        Some((row, *c.weights(row)?.get(k)?, kind))
                    };
                    let (before, odd) = (fit(c, &public), c.puzzles);
                    c.apply(&format, pool, e, &public, &ledger, &own[me.index()]);
                    if let (Some(x), Some(y)) = (before, fit(c, &public))
                        && (y.1 < x.1 * 0.05 || c.puzzles > odd)
                    {
                        against += u64::from(c.puzzles == odd);
                        if show > 0 {
                            show -= 1;
                            let (m, slot) = (public.side(me.foe()).active(0).map(|x| x.1), public.side(me.foe()).slots[0]);
                            println!(
                                "{} {:?} {}: {:.4} -> {:.4}\n   {:?} {:?} {:?} {:?}",
                                dex.species(m.map_or(Default::default(), |m| m.species)).name,
                                y.2.item.map(|i| dex.item(i).name),
                                dex.ability(y.2.ability).name,
                                x.1,
                                y.1,
                                m.map(|m| (m.hp.hp, m.status, m.item, m.ability)),
                                slot.boosts,
                                slot.volatiles,
                                public.field.weather,
                            );
                            let (own, m) = (public.side(me).active(0).map(|x| *x.1), public.side(me).slots[0]);
                            println!("   facing {} {:?} {:?}", own.map_or("-", |m| dex.species(m.species).name), m.boosts, m.volatiles);
                            for e in &events[at.saturating_sub(7)..(at + 3).min(events.len())] {
                                println!("      {}", readable(dex, e));
                            }
                        }
                    }
                }
                public.apply(e);
                ledger.apply(e, &public);
                if matches!(e, BattleEvent::Turn { .. }) {
                    for s in SideId::BOTH {
                        if let Some((row, _)) = public.side(s).active(0) {
                            turns[s.index()][row as usize] += 1;
                        }
                    }
                }
            }
            if b.result().is_some() {
                break;
            }
            for s in SideId::BOTH {
                own[s.index()] = OwnOverlay::from_battle(&b, s);
                own_team[s.index()].observe(&own[s.index()]);
            }
            for me in SideId::BOTH {
                if b.legal_actions(me).is_waiting() {
                    continue;
                }
                let side = public.side(me.foe());
                for (row, m) in side.mons.iter().enumerate().filter(|(_, m)| m.is_revealed() && !m.is_fainted()) {
                    let Some(home) = pool.home(dex, m.details_species) else { continue };
                    let Some(truth) = teams[me.foe().index()].sets.iter().find(|s| pool.home(dex, s.species) == Some(home)) else {
                        continue;
                    };
                    let sets = pool.fitting(dex, m);
                    let weights = pool.weigh(&sets, clues[me.index()].weights(row as u8));
                    let t = (turns[me.foe().index()][row] as usize / 2).min(2);
                    let list = |k: usize| {
                        let w = &weights;
                        sets.iter().enumerate().map(move |(n, &s)| (pool.set(s), if k == 0 { 1.0 } else { w[n] }))
                    };
                    for k in 0..2 {
                        if m.item == ItemState::Unknown {
                            scores[0][t][k].add(list(k).map(|(s, w)| (s.item, w)), truth.item);
                            counts[0][t] += k as u64;
                        }
                        if m.base_ability == AbilityState::Unknown {
                            scores[1][t][k].add(list(k).map(|(s, w)| (s.ability, w)), truth.ability);
                            counts[1][t] += k as u64;
                        }
                        let whole = |s: &pikapro::PokemonSet| {
                            s.moves.iter().all(|x| truth.moves.contains(x)) && s.item == truth.item && s.ability == truth.ability
                        };
                        scores[2][t][k].add(list(k).map(|(s, w)| (whole(s), w)), true);
                        counts[2][t] += k as u64;
                    }
                }
            }
            for me in SideId::BOTH {
                let k = me.index();
                if b.legal_actions(me).is_waiting() {
                    continue;
                }
                let legal = shown(&b, &own[k], &public, me);
                let view = PlayerView::new(me, &public, &own[k]).with_team(&own_team[k]);
                let mut c = policy.choose(&view, &legal, &mut rng[k]);
                if b.submit(me, c).is_err() {
                    c = b.legal_actions(me).sample(&mut rng[k]);
                    b.submit(me, c).unwrap();
                }
                clues[k].choose(match c {
                    Choice::Actions(x) => match x[0] {
                        SlotAction::Move { index, .. } => {
                            own[k].mons.iter().find(|m| m.active).and_then(|m| m.moves.get(index as usize).copied())
                        }
                        _ => None,
                    },
                    _ => None,
                });
            }
        }
        for c in &clues {
            read += u64::from(c.read);
            puzzles += u64::from(c.puzzles);
        }
        if !teams.iter().flat_map(|t| &t.sets).any(|s| dex.species(s.species).name.starts_with("Zor")) {
            plain = (plain.0 + puzzles - so_far.0, plain.1 + against - so_far.1);
        }
    }
    println!("{read} clues read, {puzzles} that no set explains; {against} spoke against the truth");
    println!("  without a Zoroark on either team: {} and {}", plain.0, plain.1);
    println!("what | turns on the field | cases | first guess right | chance given to the truth | log of it");
    for (what, (s, c)) in ["item", "ability", "whole set"].iter().zip(scores.iter().zip(&counts)) {
        for ((t, s), &c) in ["0-1", "2-3", "4+"].iter().zip(s).zip(c) {
            let x = |k: usize, j: usize| s[k].0[j] / c.max(1) as f64;
            let p = |j| format!("{:.1}% -> {:.1}%", 100.0 * x(0, j), 100.0 * x(1, j));
            let right = if *what == "whole set" { "-".to_string() } else { p(0) };
            println!("{what} | {t} | {c} | {right} | {} | {:.3} -> {:.3}", p(1), x(0, 2), x(1, 2));
        }
    }
}
