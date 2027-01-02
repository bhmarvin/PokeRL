//! Lists what random battles contain: `pool [teams]` prints each ability,
//! item and damaging move the generator gave out, with its share.
use std::collections::BTreeMap;

use pikapro::Format;
use pikapro_data::MoveCategory;
use pikapro_teams::{Mode, TeamGenerator};

fn main() {
    let n: u64 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(20_000);
    let format = Format::gen9_random_battle();
    let g = TeamGenerator::new(&format, Mode::Sets).unwrap();
    let mut c: [BTreeMap<&str, u64>; 4] = Default::default();
    for seed in 0..n {
        for s in &g.team(seed).unwrap().sets {
            *c[0].entry(format.dex.ability(s.ability).name).or_default() += 1;
            *c[1].entry(s.item.map_or("none", |i| format.dex.item(i).name)).or_default() += 1;
            for &m in &s.moves {
                let d = format.dex.move_(m);
                *c[2 + usize::from(d.category == MoveCategory::Status)].entry(d.name).or_default() += 1;
            }
            let evs = format!("{:?}", s.investment);
            if std::env::var("EVS").is_ok() {
                println!("{evs}");
            }
        }
    }
    for (title, c) in ["abilities", "items", "attacks", "status moves"].into_iter().zip(c) {
        println!("== {title} ({})", c.len());
        println!("{}", c.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    }
}
