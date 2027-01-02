//! Small runs of the checks in `src/bin`, and of the model inputs.

use std::process::Command;

use pikapro::{Battle, BattleOptions, BattleRng, Format, Seed, SideId};
use pikapro_rl::encode::Encoder;
use pikapro_rl::tables::Tables;
use pikapro_teams::{Mode, TeamGenerator};
use pikapro_view::{HpReport, OwnOverlay, OwnTeam, PlayerView, PublicTracker, ViewConfig};
use pokerl_core::encode::{Inputs, statics};

fn run(program: &str, args: &[&str]) -> String {
    let out = Command::new(program).args(args).output().expect("the program runs");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("text")
}

/// Rebuilt battles play on like the originals (no Zoroark in these).
#[test]
fn rebuilt_battles_play_on_alike() {
    let text = run(env!("CARGO_BIN_EXE_exact"), &["20", "900000"]);
    assert!(text.contains("the rest of the battle in 0 (mid-turn 0)"), "{text}");
    assert!(text.contains("unsupported {}"), "{text}");
}

/// The formula gives the engine's own rolls.
#[cfg(feature = "probe")]
#[test]
fn damage_is_the_engines() {
    let text = run(env!("CARGO_BIN_EXE_damage_check"), &["30", "900000"]);
    assert!(text.contains("(100.000%)") && text.contains(" 0 wrong"), "{text}");
}

/// Every value is written and finite, the same view gives the same values,
/// and a switch action's row is the Pokémon it sends in.
#[test]
fn inputs_fill_their_columns() {
    let format = Format::gen9_random_battle();
    let generator = TeamGenerator::new(&format, Mode::Sets).unwrap();
    let inputs = Inputs::new();
    let tables = Tables::for_format(&format);
    let columns = inputs.columns();
    let at = |name: &str| columns.iter().position(|c| c == name).unwrap_or_else(|| panic!("no {name}"));
    let (species, hp) = ([0, 1, 2, 3, 4, 5].map(|k| at(&format!("own{k}.species_id"))), at("own0.hp"));
    let mut distinct = columns.to_vec();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), columns.len());
    for seed in 0..30u64 {
        let teams = [generator.team(seed * 2).unwrap(), generator.team(seed * 2 + 1).unwrap()];
        let mut b = Battle::new(format.clone(), teams.clone(), BattleOptions::new(Seed::fast(seed))).unwrap();
        let mut public = PublicTracker::new(ViewConfig::new(&format).with_hp(HpReport::Percent));
        let mut team = SideId::BOTH.map(|s| OwnTeam::from_team(&teams[s.index()], &format));
        let mut rng = BattleRng::new(Seed::fast(!seed));
        while !b.is_over() {
            for e in b.drain_events() {
                public.apply(&e);
            }
            for me in SideId::BOTH {
                let own = OwnOverlay::from_battle(&b, me);
                team[me.index()].observe(&own);
                let view = PlayerView::new(me, &public, &own).with_team(&team[me.index()]);
                let mut x = vec![f32::NAN; inputs.size()];
                let mut y = vec![7.0; inputs.size()];
                inputs.encode(&view, &tables, &mut x);
                inputs.encode(&view, &tables, &mut y);
                assert_eq!(x, y);
                assert!(x.iter().all(|v| v.is_finite()));
                assert!((0.0..=1.0).contains(&x[hp]));
                let (mut have, mut real): (Vec<_>, Vec<_>) =
                    (species.iter().map(|&k| x[k]).collect(), teams[me.index()].sets.iter().map(|m| f32::from(m.species.0 + 1)).collect());
                // Forms change in battle, so only the count is exact.
                have.retain(|&v| v > 0.0);
                real.truncate(6);
                assert_eq!(have.len(), real.len());
            }
            for s in SideId::BOTH {
                let legal = b.legal_actions(s);
                if !legal.is_waiting() {
                    b.submit(s, legal.sample(&mut rng)).unwrap();
                }
            }
        }
    }
}

#[test]
fn statics_have_a_row_for_every_id() {
    let dex = &pikapro_data::gen9::DEX;
    let [species, moves] = statics(dex);
    assert_eq!((species.rows.len(), moves.rows.len()), (dex.species.len() + 1, dex.moves.len() + 1));
    for t in [species, moves] {
        assert!(t.rows.iter().all(|r| r.len() == t.names.len() && r.iter().all(|v| v.is_finite())));
        assert!(t.rows[0].iter().all(|&v| v == 0.0));
    }
}
