//! How often a guessed world fits, and how fast guessing and playing out is.
//!
//! `worlds [games] [first seed]`
use std::time::Instant;

use pikapro::SideId;
use pokerl_core::search::{ACTIONS, Arena, Led, Play};

fn main() {
    let mut args = std::env::args().skip(1).map(|x| x.parse::<u64>().expect("a number"));
    let (games, first) = (args.next().unwrap_or(50), args.next().unwrap_or(5_000_000));
    let policy = pikapro_rl::session::policy_by_name("simple_heuristics").expect("it exists");
    let t = Instant::now();
    let mut a = Arena::new(&(first..first + games).collect::<Vec<_>>(), 1);
    println!("set up in {:?}", t.elapsed());
    let (k, size) = (8, a.size());
    let (mut looks, mut worlds, mut plays, mut refused, mut over) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut none = 0;
    let (mut guess, mut play) = (0.0, 0.0);
    for n in 0..1000u64 {
        let who: Vec<usize> = (0..2 * games as usize).filter(|&s| a.games[s / 2].asks(SideId::BOTH[s % 2])).collect();
        if who.is_empty() {
            break;
        }
        let m = who.len() * k;
        let (mut obs, mut mask, mut asked) = (vec![0.0; m * size], vec![false; m * ACTIONS], vec![false; m]);
        let t = Instant::now();
        let fits = a.look(&who, &vec![n; who.len()], k, true, &mut obs, &mut mask, &mut asked);
        guess += t.elapsed().as_secs_f64();
        looks += who.len();
        worlds += fits.iter().filter(|x| **x).count();
        none += fits.chunks(k).filter(|f| !f.contains(&true)).count();
        let actions = a.ask(&who, &*policy);
        let list: Vec<Play> = (0..m)
            .filter(|&i| fits[i])
            .flat_map(|i| {
                let foe = asked[i].then(|| (0..ACTIONS).find(|&x| mask[i * ACTIONS + x]).expect("it is asked"));
                actions[i / k].map(|mine| Play { look: i / k, world: i % k, mine, foe, dice: 0 })
            })
            .collect();
        let mut obs = vec![0.0; list.len() * size];
        let t = Instant::now();
        let led = a.play_out(&list, false, &mut obs);
        play += t.elapsed().as_secs_f64();
        plays += led.len();
        refused += led.iter().filter(|x| **x == Led::Refused).count();
        over += led.iter().filter(|x| matches!(x, Led::Over(_))).count();
        let mut all = vec![None; 2 * games as usize];
        for (&s, x) in who.iter().zip(actions) {
            all[s] = x;
        }
        a.step(&all);
    }
    let (r, i) = a.games.iter().fold((0, 0), |x, g| (x.0 + g.refused, x.1 + g.illegal));
    println!("{looks} decisions: {worlds} of {} worlds fit, {none} decisions had none", looks * k);
    println!("{plays} played out: {refused} refused, {over} over; real games: {r} refused, {i} illegal");
    println!("{:.1} us a world, {:.1} us a play", guess * 1e6 / (looks * k) as f64, play * 1e6 / plays as f64);
}
