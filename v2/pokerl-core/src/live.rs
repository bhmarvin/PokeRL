//! A real battle, from Showdown's text: what the search starts from.
//!
//! [`Seat`] reads the lines a server sends one player (through pikapro's
//! [`ChannelSession`]) and keeps what [`Game`](crate::search::Game) keeps for
//! a player of its own battles: the log's facts, the [`Ledger`], the
//! [`Clues`] and the player's own team. Its tests play the same battles both
//! ways and check that no number differs.

use pikapro::stats::calc_stat;
use pikapro::{BattleEvent, Format, Investment, LegalActions, PokemonSet, Team};
use pikapro_data::gen9::{abilities, moves, species};
use pikapro_data::{Nature, Stat, Stats};
use pikapro_protocol::channel::request_body;
use pikapro_rl::session::{ChannelSession, SessionOptions};
use pikapro_rl::vec::{MaskLayout, SwitchBy};
use pikapro_view::{OwnMon, OwnOverlay, OwnTeam, PlayerView, PublicTracker};

use crate::clues::Clues;
use crate::ledger::Ledger;
use crate::search::{Known, Rules};

/// A set that has the stats the request shows. Random battles use EVs and
/// IVs that are all 85 and 31 but for a few exceptions; several can give the
/// same stats, and the first is taken.
fn set_of(format: &Format, mon: &OwnMon) -> PokemonSet {
    let base = format.dex.species(mon.species).base_stats;
    let [atk, def, spa, spd, spe] = mon.stats;
    let want = [mon.max_hp, atk, def, spa, spd, spe];
    let (mut evs, mut ivs) = (Stats([85u8; 6]), Stats([31u8; 6]));
    for (k, stat) in [Stat::Hp, Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].into_iter().enumerate() {
        let fits = |ev: u8, iv: u8| calc_stat(stat, base[stat], iv, ev, mon.level, Nature::Hardy) == want[k];
        // (HP EVs go down by fours, for Stealth Rock and Substitute.)
        let usual = (0..=21).map(|n| (85 - 4 * n, 31)).chain([(0, 0), (85, 0), (0, 31)]);
        let any = (0..=31).rev().flat_map(|iv| (0..=63).map(move |n| (4 * n, iv)));
        if let Some((ev, iv)) = usual.chain(any).find(|&(ev, iv)| fits(ev, iv)) {
            (evs[stat], ivs[stat]) = (ev, iv);
        }
    }
    // (A crowned Pokémon is registered as it is without its sword or shield,
    // and the request doesn't say which Greninja it is.)
    let mut set = PokemonSet::new(match mon.species {
        species::ZACIAN_CROWNED => species::ZACIAN,
        species::ZAMAZENTA_CROWNED => species::ZAMAZENTA,
        // (A lead's Tera Shift comes before the first request.)
        species::TERAPAGOS_TERASTAL => species::TERAPAGOS,
        species::GRENINJA if mon.base_ability == abilities::BATTLE_BOND => species::GRENINJA_BOND,
        other => other,
    });
    set.ability = if mon.species == species::TERAPAGOS_TERASTAL { abilities::TERA_SHIFT } else { mon.base_ability };
    set.level = mon.level;
    set.item = mon.item;
    set.nature = Nature::Hardy;
    set.investment = Investment::Evs { evs, ivs };
    // (A lead's Imposter has copied the foe's moves before the first request.)
    set.moves = if mon.species == species::DITTO { [moves::TRANSFORM].into_iter().collect() } else { mon.moves };
    set.tera_type = Some(mon.tera_type);
    set.gender = Some(mon.gender);
    set
}

/// The player's team as its first request shows it.
pub fn team_of(format: &Format, own: &OwnOverlay) -> Team {
    let mut mons: Vec<&OwnMon> = own.mons.iter().collect();
    mons.sort_by_key(|m| m.id);
    Team::new(mons.into_iter().map(|m| set_of(format, m)).collect())
}

/// What the first request settles.
#[derive(Debug)]
struct Mine {
    team: Team,
    own_team: OwnTeam,
    clues: Clues,
}

/// One player's seat in a battle on a server.
#[derive(Debug)]
pub struct Seat {
    session: ChannelSession,
    public: PublicTracker,
    ledger: Ledger,
    /// The player's own side as of its last request.
    own: OwnOverlay,
    mine: Option<Mine>,
    /// Events that came while a choice was still due: the request came
    /// before the log that led to it. Showdown sends it after.
    pub early: u32,
}

impl Seat {
    /// A gen 9 random battle's seat; `username` is the player's own.
    pub fn new(rules: &Rules, username: &str) -> Result<Seat, String> {
        let options = SessionOptions::default()
            .with_masks(MaskLayout::Factored)
            .with_switch_by(SwitchBy::Position)
            .with_username(Some(username.to_string()));
        let mut session = ChannelSession::for_format(rules.format.clone(), false, options)?;
        session.keep_events();
        let public = *session.tracker();
        Ok(Seat { session, public, ledger: Ledger::new(), own: OwnOverlay::default(), mine: None, early: 0 })
    }

    /// Reads one line.
    pub fn feed(&mut self, rules: &Rules, line: &str) {
        let due = self.session.needs_action();
        self.session.feed(line);
        let events = self.session.take_events();
        let asked = request_body(line).is_some() && self.session.overlay().mons.iter().next().is_some();
        if asked && self.mine.is_none() {
            let own = self.session.overlay();
            let mut team = team_of(&rules.format, own);
            for e in &events {
                // (A lead's Booster Energy or Seed can be gone by then.)
                if let BattleEvent::ItemEnd { actor, item, .. } = e
                    && actor.pos.side == own.side
                    && let Some(set) = team.sets.get_mut(actor.id as usize)
                {
                    set.item = set.item.or(Some(*item));
                }
            }
            self.mine = Some(Mine {
                own_team: OwnTeam::from_team(&team, &rules.format),
                clues: Clues::new(&rules.format, self.session.overlay().side, &team),
                team,
            });
        }
        if due && !asked && !events.is_empty() {
            self.early += 1;
        }
        for e in &events {
            self.read(rules, e);
        }
        if asked && let Some(m) = &mut self.mine {
            self.own = *self.session.overlay();
            m.own_team.observe(&self.own);
        }
    }

    fn read(&mut self, rules: &Rules, e: &BattleEvent) {
        if let Some(m) = &mut self.mine {
            m.clues.apply(&rules.format, rules.pool, e, &self.public, &self.ledger, &self.own);
        }
        self.public.apply(e);
        self.ledger.apply(e, &self.public);
    }

    /// Whether the player must choose now.
    pub fn asks(&self) -> bool {
        self.mine.is_some() && self.session.needs_action()
    }

    pub fn session(&self) -> &ChannelSession {
        &self.session
    }

    /// What the player's request shows it can do.
    pub fn legal(&mut self) -> LegalActions {
        self.session.legal()
    }

    /// What the player knows; `None` before its first request.
    pub fn known(&self) -> Option<Known> {
        let m = self.mine.as_ref()?;
        Some(Known {
            me: self.own.side,
            public: self.public,
            ledger: self.ledger,
            clues: m.clues.clone(),
            own: *self.session.overlay(),
            own_team: m.own_team,
            team: m.team.clone(),
        })
    }

    /// The network's numbers and the allowed actions.
    pub fn observe(&mut self, rules: &Rules, obs: &mut [f32], mask: &mut [bool]) {
        obs.fill(0.0);
        mask.fill(false);
        let legal = self.legal();
        if let Some(m) = &self.mine {
            let own = self.session.overlay();
            let view = PlayerView::new(own.side, &self.public, own).with_team(&m.own_team);
            rules.encode(&view, obs);
            if self.session.needs_action() {
                rules.mask(&legal, own, mask);
            }
        }
    }

    /// Chooses an action: the text that tells the server.
    pub fn choose(&mut self, rules: &Rules, action: usize) -> Result<String, String> {
        let legal = self.legal();
        let own = *self.session.overlay();
        let text = self.session.choice(&[action as i64])?;
        if let Some(m) = &mut self.mine {
            m.clues.choose(rules.chosen_move(&legal, &own, action));
        }
        Ok(text)
    }

    /// Lets one of pikapro's built-in bots choose, for tests.
    pub fn choose_builtin(&mut self, name: &str, seed: u64) -> Result<String, String> {
        self.session.choose_builtin(name, seed)
    }
}

#[cfg(test)]
mod tests {
    use pikapro::SideId;
    use pikapro_protocol::{Perspective, Renderer};
    use pikapro_rl::encode::Encoder;
    use pikapro_rl::session::policy_by_name;
    use pikapro_teams::{Mode, TeamGenerator};

    use super::*;
    use crate::search::tests::reading;
    use crate::search::{ACTIONS, Game};

    /// Sends a player what the battle has said since `from`.
    fn send(rules: &Rules, g: &Game, side: SideId, seat: &mut Seat, from: usize) {
        let r = Renderer::new(&rules.format, Perspective::Player(side));
        for line in r.log(&g.log[from..]) {
            seat.feed(rules, &line);
        }
        if !g.battle.is_over() {
            seat.feed(rules, &format!("|request|{}", r.request_json(&g.battle.request_data(side))));
        }
    }

    /// All that is known but for which of the foe's Pokémon was whose number.
    fn but_order(known: &Known) -> String {
        let mut all = format!("{known:?}");
        for (what, ends) in [("row_of_id: [", "]"), ("pressure_taken: Some((", "MoveId"), ("ability_lost: Some((", "AbilityId"), (", active: true, id: ", " }"), (", active: false, id: ", " }")] {
            let mut parts = all.split(what);
            let first = parts.next().expect("there is one").to_string();
            all = parts.fold(first, |all, p| all + p.split_once(ends).expect("it ends").1);
        }
        all
    }

    /// The same battle played by [`Game`] and read from Showdown's text: what
    /// the network sees, what can be done and every number a search reads
    /// are the same at every decision, bit for bit.
    #[test]
    fn text_reads_as_the_battle_does() {
        let rules = Rules::new();
        let generator = TeamGenerator::new(&rules.format, Mode::Sets).expect("a random format");
        let policy = policy_by_name("simple_heuristics").expect("it exists");
        let size = rules.inputs.size();
        let (mut same, mut deep, mut refused) = (0, 0, 0);
        for seed in 0..80u64 {
            let mut g = Game::new(&rules, &generator, 7_200_000 + seed);
            let mut seats = SideId::BOTH.map(|_| Seat::new(&rules, "").expect("a seat"));
            for me in SideId::BOTH {
                send(&rules, &g, me, &mut seats[me.index()], 0);
            }
            for n in 0..600u64 {
                if g.battle.is_over() {
                    break;
                }
                let mut actions = [None; 2];
                for me in SideId::BOTH {
                    let seat = &mut seats[me.index()];
                    assert_eq!(seat.asks(), g.asks(me), "game {seed}, step {n}");
                    if !g.asks(me) {
                        continue;
                    }
                    let (mut a, mut b) = ((vec![0.0; size], [false; ACTIONS]), (vec![0.0; size], [false; ACTIONS]));
                    g.observe(&rules, me, &mut a.0, &mut a.1);
                    seat.observe(&rules, &mut b.0, &mut b.1);
                    let wrong: Vec<usize> = (0..size).filter(|&k| a.0[k].to_bits() != b.0[k].to_bits()).collect();
                    assert!(wrong.is_empty() && a.1 == b.1, "game {seed}, step {n}: {wrong:?} {:?} {:?}", a.1, b.1);
                    same += 1;
                    if n % 4 == seed % 4 {
                        let (x, y) = (g.known(me), seat.known().expect("it was asked"));
                        for row in 0..6 {
                            assert_eq!(x.clues.weights(row), y.clues.weights(row), "game {seed}, step {n}, foe {row}");
                        }
                        // The one thing that may differ is how the foe's team
                        // was ordered when the battle started, which no player
                        // sees. (It decides whom a guessed Roar drags out.)
                        let (one, other) = (but_order(&x), but_order(&y));
                        if let Some(at) = one.bytes().zip(other.bytes()).position(|(a, b)| a != b) {
                            let near = |s: &str| s[at.saturating_sub(300)..(at + 60).min(s.len())].to_string();
                            panic!("game {seed}, step {n}:\n{}\n{}", near(&one), near(&other));
                        }
                        let text = reading(&rules, Known { public: x.public, ledger: x.ledger, ..y }, &seat.legal(), n);
                        assert!(reading(&rules, x, &g.legal(me), n) == text, "game {seed}, step {n}: the search");
                        deep += 1;
                    }
                    actions[me.index()] = g.ask(&rules, me, &*policy);
                }
                for me in SideId::BOTH {
                    if let Some(a) = actions[me.index()] {
                        seats[me.index()].choose(&rules, a).expect("it is allowed");
                    }
                }
                let (from, was) = (g.log.len(), g.refused);
                g.step(&rules, actions);
                if g.refused > was {
                    // (A server says so in words the channel tests of pikapro cover.)
                    refused += 1;
                    break;
                }
                for me in SideId::BOTH {
                    send(&rules, &g, me, &mut seats[me.index()], from);
                }
            }
            for s in &seats {
                assert_eq!((s.session().error(), s.session().unknown_line_texts(), s.early), (None, &[][..], 0));
            }
        }
        println!("{same} decisions the same, {deep} of them looked into; {refused} battles cut short by a hidden trap");
        assert!(same > 3000 && deep > 800);
    }
}
