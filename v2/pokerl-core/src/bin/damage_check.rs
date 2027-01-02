//! Compares the damage calculator with the running engine: at every decision
//! of random battles, each active Pokémon uses each of its attacks on the
//! other (in a copy of the battle), now and then Terastallized first, and
//! what the engine rolled must be one of the calculator's 16 rolls.
//!
//! `damage_check [battles] [first seed]`, with `SHOW=<move, ability or item>`
//! to print the misses it is part of, and `JSON=<file>` to write positions
//! for the comparison with PokeRL's Python calculator.

use std::collections::{BTreeMap, HashMap};

use pikapro::{Battle, BattleEvent, BattleOptions, BattleRng, Choice, Format, Position, Seed, SideId};
use pikapro_data::{MoveCategory, MoveId};
use pikapro_teams::{Mode, TeamGenerator};
use pokerl_core::damage::{self, Fighter, Outcome};
use pokerl_core::facts;

fn choose(b: &Battle, side: SideId, rng: &mut BattleRng) -> Choice {
    let l = b.legal_actions(side);
    for _ in 0..20 {
        let c = l.sample(rng);
        if !format!("{c:?}").contains("Switch") || rng.random(100) < 25 {
            return c;
        }
    }
    l.sample(rng)
}

#[derive(Default)]
struct Tally {
    rolls: u64,
    matched: u64,
    immune: u64,
    immune_wrong: u64,
    /// The calculator has damage and the engine rolled none: a move that
    /// failed, missed or was blocked.
    nothing: HashMap<&'static str, u64>,
    wrong: BTreeMap<String, (u64, String)>,
    speed: u64,
    /// Hits that Disguise or Ice Face takes.
    masks: u64,
    /// Triple Axel's second and third hits: wrong, right.
    later: [u64; 2],
    speed_wrong: u64,
}

fn main() {
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (battles, first) = (args.first().copied().unwrap_or(1000), args.get(1).copied().unwrap_or(1));
    let show = std::env::var("SHOW").unwrap_or_default();
    let mut json = std::env::var("JSON").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let format = Format::gen9_random_battle();
    let teams = TeamGenerator::new(&format, Mode::Sets).unwrap();
    let mut t = Tally::default();
    let mut seen: HashMap<MoveId, u64> = HashMap::new();
    for g in 0..battles {
        let seed = first + g;
        let pair = [teams.team(2 * seed).unwrap(), teams.team(2 * seed + 1).unwrap()];
        let mut b = Battle::new(format.clone(), pair, BattleOptions::new(Seed::fast(seed))).unwrap();
        let mut rng = BattleRng::new(Seed::fast(seed ^ 0x5a5a));
        for step in 0..600u64 {
            if b.result().is_some() {
                break;
            }
            let both = SideId::BOTH.iter().all(|&s| matches!(b.request(s), pikapro::Request::Move));
            if both {
                for side in SideId::BOTH {
                    probe(&mut t, &b, side, seed * 1000 + step, &show, &mut seen, json.as_mut());
                }
            }
            let choices = SideId::BOTH.map(|s| (!b.legal_actions(s).is_waiting()).then(|| choose(&b, s, &mut rng)));
            for (s, c) in SideId::BOTH.into_iter().zip(choices) {
                if let Some(c) = c {
                    b.submit(s, c).unwrap();
                }
            }
        }
    }
    println!("{} rolls, {} match ({:.3}%)", t.rolls, t.matched, 100.0 * t.matched as f64 / t.rolls as f64);
    println!("{} immune as the engine says, {} not", t.immune, t.immune_wrong);
    println!("{} speeds, {} wrong", t.speed, t.speed_wrong);
    println!("{} hits on a Disguise or Ice Face; Triple Axel's later hits wrong, right: {:?}", t.masks, t.later);
    println!("{} attacks seen", seen.len());
    let mut n: Vec<_> = t.nothing.iter().collect();
    n.sort_by_key(|x| std::cmp::Reverse(*x.1));
    println!("no roll where the calculator has damage: {:?}", &n[..n.len().min(25)]);
    let mut w: Vec<_> = t.wrong.iter().collect();
    w.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for (k, (n, example)) in w.iter().take(40) {
        println!("{n:6} {k}\n       {example}");
    }
}

#[allow(clippy::too_many_arguments)]
fn probe(
    t: &mut Tally,
    b: &Battle,
    side: SideId,
    seed: u64,
    show: &str,
    seen: &mut HashMap<MoveId, u64>,
    mut json: Option<&mut std::io::BufWriter<std::fs::File>>,
) {
    let dex = b.format().dex;
    let Some(slot) = b.state().side(side).active[0] else { return };
    let moves: Vec<MoveId> = b.state().side(side).team[slot as usize].moves.iter().map(|m| m.id).collect();
    for (n, &id) in moves.iter().enumerate() {
        let data = dex.move_(id);
        if data.category == MoveCategory::Status {
            continue;
        }
        let mut f = b.fork(Seed::fast(seed * 8 + n as u64));
        if (seed + n as u64) % 3 == 0 && !f.state().side(side).team[slot as usize].terastallized {
            f.probe_tera(side);
        }
        let (us, them) = (Position::new(side, 0), Position::new(side.foe(), 0));
        let (att, def) = (facts::fighter(dex, f.state(), us), facts::fighter(dex, f.state(), them));
        if att.hp == 0 || def.hp == 0 {
            return;
        }
        // Nobody has anything left to do: the move comes last.
        let acted = f.state().side(side.foe()).team[0].volatile_counters.settled;
        let mut scene = facts::scene(f.state(), side, (&att, &def), true, acted);
        t.speed += 1;
        let real = f.fork(Seed::fast(1)).probe_speed(side);
        if real != scene.speeds.0 && t.speed_wrong < 10 {
            println!("speed {} for {real}: {att:?}", scene.speeds.0);
        }
        t.speed_wrong += u64::from(real != scene.speeds.0);
        *seen.entry(id).or_default() += 1;
        let log = f.events().len();
        let rolls = f.probe_move(side, id);
        let immune = f.events()[log..]
            .iter()
            .any(|e| matches!(e, BattleEvent::Immune { .. } | BattleEvent::ImmuneFrom { .. }));
        let calc = damage::damage(dex, &att, &def, &scene, id, 1);
        let Some(r) = rolls.first().filter(|r| r.move_id == id) else {
            match calc {
                Outcome::Immune => t.immune += 1,
                _ if immune => {
                    t.immune_wrong += 1;
                    if t.immune_wrong < 10 {
                        println!("immune: {} {att:?}\n  {def:?}", data.name);
                    }
                }
                Outcome::Hit(_) => *t.nothing.entry(data.name).or_default() += 1,
                Outcome::NoFormula => {}
            }
            continue;
        };
        scene.crit = r.crit;
        let calc = damage::damage(dex, &att, &def, &scene, id, 1);
        if matches!(calc, Outcome::Hit(h) if h.max() == 0) && def.face {
            t.masks += 1;
            continue;
        }
        t.rolls += 1;
        let ok = match calc {
            Outcome::Hit(h) => (0..16).any(|n| h.roll(n) == r.damage),
            _ => false,
        };
        // Three in ten of them double, and only the engine knows which.
        if !ok && id == pikapro_data::gen9::moves::FICKLE_BEAM {
            t.rolls -= 1;
            continue;
        }
        if id == pikapro_data::gen9::moves::TRIPLE_AXEL {
            for (n, r) in rolls.iter().enumerate().skip(1) {
                let scene = damage::Scene { crit: r.crit, ..scene };
                let Outcome::Hit(h) = damage::damage(dex, &att, &def, &scene, id, n as u8 + 1) else { continue };
                t.later[usize::from((0..16).any(|n| h.roll(n) == r.damage))] += 1;
            }
        }
        if let Some(out) = json.as_mut().filter(|_| !r.crit) {
            write_case(out, dex, &att, &def, &f, side, &scene, id, r.damage, &calc);
        }
        if ok {
            t.matched += 1;
            continue;
        }
        let name = |f: &Fighter| {
            let item = f.item.map_or("none", |i| dex.item(i).name);
            format!("{} {} {}", dex.species(f.species).name, dex.ability(f.ability).name, item)
        };
        let rolls = match calc {
            Outcome::Hit(h) => format!("{}-{}", h.min(), h.max()),
            o => format!("{o:?}"),
        };
        let text = format!(
            "{} -> {} | {} dealt, calc {rolls} crit={} tera={:?}/{:?} {:?} {:?}",
            name(&att), name(&def), r.damage, r.crit, att.tera, def.tera, scene.weather, scene.terrain
        );
        if !show.is_empty() && format!("{} {text}", data.name).contains(show) {
            println!("{} {text}\n  {att:?}\n  {def:?}\n  {scene:?}", data.name);
        }
        let e = t.wrong.entry(data.name.to_string()).or_insert((0, text));
        e.0 += 1;
    }
}

/// One position as JSON, for the Python side.
#[allow(clippy::too_many_arguments)]
fn write_case(
    out: &mut impl std::io::Write,
    dex: &pikapro_data::Dex,
    att: &Fighter,
    def: &Fighter,
    b: &Battle,
    side: SideId,
    scene: &damage::Scene,
    id: MoveId,
    dealt: u32,
    calc: &Outcome,
) {
    let _ = b;
    let _ = side;
    let mon = |f: &Fighter| {
        let types: Vec<String> = f.types.iter().flatten().map(|t| format!("\"{t:?}\"")).collect();
        let own: Vec<String> = f.own_types.iter().flatten().map(|t| format!("\"{t:?}\"")).collect();
        format!(
            "{{\"species\":\"{}\",\"level\":{},\"stats\":{:?},\"hp\":{},\"max_hp\":{},\"boosts\":{:?},\"types\":[{}],\"own_types\":[{}],\"tera\":{},\"ability\":\"{}\",\"item\":{},\"status\":\"{:?}\",\"weight_hg\":{}}}",
            dex.species(f.species).name, f.level, f.stats, f.hp, f.max_hp, f.boosts, types.join(","), own.join(","),
            f.tera.map_or("null".into(), |t| format!("\"{t:?}\"")),
            dex.ability(f.ability).name,
            f.item.map_or("null".into(), |i| format!("\"{}\"", dex.item(i).name)),
            f.status, dex.species(f.species).weight_hg
        )
    };
    let (lo, hi) = match calc {
        Outcome::Hit(h) => (h.min() as i64, h.max() as i64),
        _ => (-1, -1),
    };
    writeln!(
        out,
        "{{\"move\":\"{}\",\"dealt\":{dealt},\"calc\":[{lo},{hi}],\"weather\":{},\"terrain\":{},\"screens\":[{},{},{}],\"att\":{},\"def\":{}}}",
        dex.move_(id).name,
        scene.weather.map_or("null".into(), |w| format!("\"{w:?}\"")),
        scene.terrain.map_or("null".into(), |w| format!("\"{w:?}\"")),
        scene.reflect, scene.light_screen, scene.aurora_veil, mon(att), mon(def)
    )
    .unwrap();
}
