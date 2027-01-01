//! The exact rebuild test: play random battles, and at every decision
//! rebuild the battle from what each player saw plus the true hidden facts.
//! The rebuilt battle and the original, given the same dice and choices,
//! must play on the same.
//!
//! `exact [battles] [first seed] [switch percent]`
//!
//! With `WHY=1` it prints the fields that were off at each position that
//! played on differently.

use std::collections::BTreeMap;

use pikapro::{Battle, BattleEvent, BattleOptions, BattleRng, Choice, Format, Seed, SideId, Snapshot};
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{HpReport, OwnOverlay, OwnTeam, PlayerView, PublicTracker, ViewConfig};
use pokerl_core::{Guess, Ledger, rebuild};

/// The fields where two snapshots differ, by their path in the debug print.
fn diff(a: &Snapshot, b: &Snapshot) -> Vec<(String, String)> {
    fn leaves(s: &Snapshot) -> Vec<(String, String)> {
        let text = format!("{s:#?}");
        let mut path: Vec<String> = Vec::new();
        let mut counts: Vec<usize> = vec![0];
        let mut out = Vec::new();
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with(['}', ']', ')']) {
                path.pop();
                counts.pop();
                continue;
            }
            let (key, value) = match t.split_once(": ") {
                Some((k, v)) if !k.contains('(') => (k.to_string(), v),
                _ => (format!("{}", counts.last().unwrap()), t),
            };
            *counts.last_mut().unwrap() += 1;
            if value.ends_with(['{', '[', '(']) {
                path.push(key);
                counts.push(0);
            } else {
                out.push((format!("{}.{key}", path.join(".")), value.trim_end_matches(',').to_string()));
            }
        }
        out
    }
    let (a, b): (BTreeMap<_, _>, BTreeMap<_, _>) = (leaves(a).into_iter().collect(), leaves(b).into_iter().collect());
    let mut out = Vec::new();
    for k in a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))) {
        let (x, y) = (a.get(k), b.get(k));
        if x != y {
            let s = |v: Option<&String>| v.map_or("-", |v| v.as_str()).to_string();
            out.push((k.clone(), format!("{} -> {}", s(x), s(y))));
        }
    }
    out
}

/// The path without team positions and sides, to count alike ones together.
fn general(path: &str) -> String {
    path.split('.').filter(|p| p.parse::<u32>().is_err()).collect::<Vec<_>>().join(".")
}

/// A choice: now and then a switch, mostly a move.
fn choose(b: &Battle, side: SideId, rng: &mut BattleRng, switches: u32) -> Choice {
    let l = b.legal_actions(side);
    for _ in 0..20 {
        let c = l.sample(rng);
        let text = format!("{c:?}");
        if !text.contains("Switch") || rng.random(100) < switches {
            return c;
        }
    }
    l.sample(rng)
}

/// Plays both on to the end with the same dice; the first difference.
fn play_on(x: &mut Battle, y: &mut Battle, seed: u64) -> Option<(u32, String)> {
    let mut r = BattleRng::new(Seed::fast(seed));
    for step in 0.. {
        if x.events() != y.events() {
            let k = x.events().iter().zip(y.events()).take_while(|(a, b)| a == b).count();
            return Some((step, format!("event {:?} / {:?}", x.events().get(k), y.events().get(k))));
        }
        for s in SideId::BOTH {
            if x.legal_actions(s).slot(0) != y.legal_actions(s).slot(0) {
                return Some((step, "legal actions".into()));
            }
        }
        if x.is_over() {
            return None;
        }
        x.drain_events();
        y.drain_events();
        let choices = SideId::BOTH.map(|s| (!x.legal_actions(s).is_waiting()).then(|| choose(x, s, &mut r, 30)));
        for (s, c) in SideId::BOTH.into_iter().zip(choices) {
            let Some(c) = c else { continue };
            if x.submit(s, c).is_err() != y.submit(s, c).is_err() {
                return Some((step, "a choice only one takes".into()));
            }
        }
    }
    None
}

/// What a run found.
#[derive(Default)]
struct Found {
    points: u64,
    mid: u64,
    mid_bad: u64,
    step_bad: u64,
    end_bad: u64,
    /// Positions in battles with a Zoroark, and how many of those were off.
    zoroark: u64,
    zoroark_bad: u64,
    compared: u64,
    compared_bad: u64,
    unsupported: BTreeMap<String, u64>,
    fields: BTreeMap<String, (u64, String)>,
    plays: BTreeMap<String, (u64, String)>,
}

impl Found {
    fn add(&mut self, o: Found) {
        for (a, b) in [
            (&mut self.points, o.points),
            (&mut self.mid, o.mid),
            (&mut self.mid_bad, o.mid_bad),
            (&mut self.step_bad, o.step_bad),
            (&mut self.end_bad, o.end_bad),
            (&mut self.zoroark, o.zoroark),
            (&mut self.zoroark_bad, o.zoroark_bad),
            (&mut self.compared, o.compared),
            (&mut self.compared_bad, o.compared_bad),
        ] {
            *a += b;
        }
        for (k, n) in o.unsupported {
            *self.unsupported.entry(k).or_default() += n;
        }
        for (mine, theirs) in [(&mut self.fields, o.fields), (&mut self.plays, o.plays)] {
            for (k, (n, e)) in theirs {
                mine.entry(k).or_insert((0, e)).0 += n;
            }
        }
    }
}

struct Setup {
    format: Format,
    generator: TeamGenerator,
    switches: u32,
    /// Compare the fields too at every this many positions (slow); 0 never.
    compare: u64,
    /// Print each difference of the fields whose name has this in it.
    show: String,
    /// Print what was different at each position that played on differently.
    why: bool,
    /// Print every event.
    log: bool,
}

/// One battle, rebuilt at every decision for whoever has one.
fn battle(setup: &Setup, seed: u64, found: &mut Found) {
    let Setup { format, generator, switches, compare, show, .. } = setup;
    let teams = [generator.team(seed * 2).unwrap(), generator.team(seed * 2 + 1).unwrap()];
    let mut b = Battle::new(format.clone(), teams.clone(), BattleOptions::new(Seed::fast(seed))).unwrap();
    let mut public = PublicTracker::new(ViewConfig::new(format).with_hp(HpReport::Percent));
    let mut ledger = Ledger::new();
    let mut own_team = SideId::BOTH.map(|s| OwnTeam::from_team(&teams[s.index()], format));
    let mut rng = BattleRng::new(Seed::fast(!seed));
    let mut k = 0u64;
    let illusion = [pikapro_data::gen9::abilities::ILLUSION];
    let zoroark = teams.iter().flat_map(|t| &t.sets).any(|m| illusion.contains(&m.ability));
    loop {
        let events: Vec<BattleEvent> = b.drain_events().collect();
        for e in &events {
            if setup.log {
                println!("{e:?}");
            }
            public.apply(e);
            ledger.apply(e, &public);
        }
        if b.is_over() {
            break;
        }
        let truth = b.snapshot().expect("a battle waiting for both sides");
        let guess = Guess::from_truth(&b, &teams, &public);
        for me in SideId::BOTH {
            let own = OwnOverlay::from_battle(&b, me);
            own_team[me.index()].observe(&own);
            if b.legal_actions(me).is_waiting() {
                continue;
            }
            k += 1;
            found.points += 1;
            found.zoroark += u64::from(zoroark);
            found.mid += u64::from(truth.mid_turn);
            let view = PlayerView::new(me, &public, &own).with_team(&own_team[me.index()]);
            let at = format!("seed {seed} turn {} {me:?} mid {}", b.turn(), truth.mid_turn);
            let dice = seed.wrapping_mul(1_000_003).wrapping_add(k);
            let made = match rebuild(format, &view, &ledger, &guess) {
                Ok(s) => s,
                Err(e) => {
                    *found.unsupported.entry(e.0.into()).or_default() += 1;
                    continue;
                }
            };
            let mut x = b.fork(Seed::fast(dice));
            x.drain_events();
            let mut y = match Battle::from_snapshot(format.clone(), &made, BattleOptions::new(Seed::fast(dice))) {
                Ok(y) => y,
                Err(e) => {
                    *found.unsupported.entry(format!("{e}")).or_default() += 1;
                    continue;
                }
            };
            if *compare > 0 && k.is_multiple_of(*compare) {
                let d = diff(&truth, &y.snapshot().unwrap());
                found.compared += 1;
                found.compared_bad += u64::from(!d.is_empty());
                let mut seen = std::collections::BTreeSet::new();
                for (path, what) in d {
                    let key = general(&path);
                    if !show.is_empty() && key.contains(show.as_str()) {
                        println!("{at}: {path}: {what}");
                    }
                    if seen.insert(key.clone()) {
                        found.fields.entry(key).or_insert((0, format!("{what} ({at})"))).0 += 1;
                    }
                }
            }
            let start = y.snapshot().ok();
            if let Some((step, what)) = play_on(&mut x, &mut y, dice) {
                if let Some(start) = start.filter(|_| setup.why) {
                    println!("{at} +{step} zoroark {zoroark}: {}", what.chars().take(400).collect::<String>());
                    for (path, what) in diff(&truth, &start) {
                        println!("    {path}: {what}");
                    }
                }
                found.end_bad += 1;
                found.zoroark_bad += u64::from(zoroark);
                found.mid_bad += u64::from(truth.mid_turn);
                found.step_bad += u64::from(step <= 1);
                let kind: String = what.split(" / ").map(|p| p.split('{').next().unwrap_or("")).collect();
                found.plays.entry(kind).or_insert((0, format!("{at} +{step}: {what}"))).0 += 1;
            }
        }
        let choices =
            SideId::BOTH.map(|s| (!b.legal_actions(s).is_waiting()).then(|| choose(&b, s, &mut rng, *switches)));
        for (s, c) in SideId::BOTH.into_iter().zip(choices) {
            if let Some(c) = c {
                b.submit(s, c).unwrap();
            }
        }
    }
}

fn main() {
    let arg = |k, d| std::env::args().nth(k).and_then(|s| s.parse::<u64>().ok()).unwrap_or(d);
    let (n, first) = (arg(1, 200), arg(2, 0));
    let env = |k| std::env::var(k).unwrap_or_default();
    let format = Format::gen9_random_battle();
    let generator = TeamGenerator::new(&format, Mode::Sets).unwrap();
    let setup = Setup {
        format,
        generator,
        switches: arg(3, 30) as u32,
        compare: env("COMPARE").parse().unwrap_or(0),
        show: env("SHOW"),
        why: !env("WHY").is_empty(),
        log: !env("LOG").is_empty(),
    };
    let threads = std::thread::available_parallelism().map_or(1, |x| x.get()) as u64;
    let found = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let setup = &setup;
                scope.spawn(move || {
                    let mut found = Found::default();
                    for seed in (first..first + n).filter(|s| s % threads == t) {
                        battle(setup, seed, &mut found);
                    }
                    found
                })
            })
            .collect();
        let mut all = Found::default();
        for w in workers {
            all.add(w.join().expect("a worker"));
        }
        all
    });
    let sorted = |m: BTreeMap<String, (u64, String)>| {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|x| core::cmp::Reverse(x.1.0));
        v
    };
    if found.compared > 0 {
        println!("-- fields that differ, in {} positions compared ({} with any)", found.compared, found.compared_bad);
        for (k, (c, e)) in sorted(found.fields).into_iter().take(80) {
            println!("{c:7} {k}: {e}");
        }
    }
    println!("-- first difference when playing on");
    for (k, (c, e)) in sorted(found.plays).into_iter().take(40) {
        println!("{c:7} {k}: {}", e.chars().take(700).collect::<String>());
    }
    println!("unsupported {:?}", found.unsupported);
    println!(
        "positions {} (mid-turn {}): the next turn differs in {}, the rest of the battle in {} (mid-turn {})",
        found.points, found.mid, found.step_bad, found.end_bad, found.mid_bad
    );
    println!(
        "battles with a Zoroark: {} positions, {} differ; the others: {} positions, {} differ",
        found.zoroark,
        found.zoroark_bad,
        found.points - found.zoroark,
        found.end_bad - found.zoroark_bad
    );
}
