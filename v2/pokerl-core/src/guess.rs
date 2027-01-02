//! What a player can't see, written down.
//!
//! [`Guess`] is the whole list: anything [`rebuild`](crate::rebuild()) needs
//! that isn't in here comes from the player's view. So a guess made from the
//! truth ([`Guess::from_truth`]) can't help the rebuild by accident, and a
//! guesser knows exactly what it has to fill in.

use pikapro::rebuild::{MAX_QUEUED, QueuedAction};
use pikapro::state::Volatiles;
use pikapro::util::StackVec;
use pikapro::{Battle, PokemonSet, SideId, Status, Team};
use pikapro_protocol::details_species;
use pikapro_view::{PlayerView, PublicTracker};

/// One Pokémon's hidden side.
#[derive(Clone, Debug)]
pub struct MonGuess {
    /// Its identity in the rebuilt battle ([`pikapro::PokemonState::id`]).
    pub id: u8,
    /// The public row of it, if it has been seen (under Illusion: of itself,
    /// not of its disguise).
    pub row: Option<u8>,
    /// The set it started the battle with.
    pub set: PokemonSet,
    /// Its exact HP (a player sees a foe's in percent).
    pub hp: u16,
    /// Sleep's counter, as [`Status::Sleep`] has it. 0 if it isn't asleep.
    pub sleep: u8,
    /// Confusion checks left ([`pikapro::state::VolatileCounters::confusion`]).
    pub confusion: u8,
    /// Turns left of a partial trap it is in.
    pub partial_trap: u8,
    /// Twice the HP its substitute has left: the log doesn't show it, to
    /// either player.
    pub substitute: u16,
    /// A rampage's counters (Outrage): the turns left as the engine counts
    /// them, and the length it drew. Zeros when it isn't on one.
    pub rampage: (u8, u8),
    /// It is on the field disguised as the Pokémon with this id.
    pub illusion: Option<u8>,
}

impl Default for MonGuess {
    fn default() -> MonGuess {
        MonGuess {
            id: 0,
            row: None,
            set: PokemonSet::new(pikapro_data::SpeciesId::default()),
            hp: 0,
            sleep: 0,
            confusion: 0,
            partial_trap: 0,
            substitute: 0,
            rampage: (0, 0),
            illusion: None,
        }
    }
}

/// One side's hidden facts.
#[derive(Clone, Debug, Default)]
pub struct SideGuess {
    /// Its Pokémon in their current team order, the one on the field first.
    pub mons: Vec<MonGuess>,
}

/// Everything a rebuild needs beyond the player's view.
#[derive(Clone, Debug, Default)]
pub struct Guess {
    /// Both sides: a player's own also has dice it never saw (its sleep).
    pub sides: [SideGuess; 2],
    /// What is still to happen this turn, if it stopped for a switch: the
    /// foe's move, which the player hasn't seen.
    pub queued: StackVec<QueuedAction, MAX_QUEUED>,
    /// Whether the end-of-turn effects are still to come, if it did.
    pub residual: bool,
}

impl Guess {
    /// The right answer: the hidden facts of `battle`, which was played with
    /// `teams`, whose public record is `public`.
    pub fn from_truth(battle: &Battle, teams: &[Team; 2], public: &PublicTracker) -> Guess {
        let mut out = Guess::default();
        for side in SideId::BOTH {
            for mon in battle.state().side(side).team.iter() {
                let c = &mon.volatile_counters;
                // A random team has one of each species, so a record is its
                // Pokémon's when the species is. (The tracker's own link from
                // identity to row follows an Illusion's disguise.)
                let shown = details_species(mon.base_species);
                let row = public.side(side).mons.iter().position(|r| r.is_revealed() && r.details_species == shown);
                let mut set = teams[side.index()].sets[mon.id as usize].clone();
                set.gender = Some(mon.gender);
                let locked = mon.volatiles.has(Volatiles::LOCKED_MOVE);
                out.sides[side.index()].mons.push(MonGuess {
                    id: mon.id,
                    row: row.map(|r| r as u8),
                    set,
                    hp: mon.hp,
                    sleep: if let Status::Sleep { turns } = mon.status { turns } else { 0 },
                    confusion: if mon.volatiles.has(Volatiles::CONFUSION) { c.confusion } else { 0 },
                    partial_trap: if mon.volatiles.has(Volatiles::PARTIALLY_TRAPPED) { c.partially_trapped } else { 0 },
                    substitute: if mon.volatiles.has(Volatiles::SUBSTITUTE) { c.substitute_hp_halves } else { 0 },
                    rampage: if locked { (c.locked_move, c.locked_true_duration) } else { (0, 0) },
                    illusion: mon.illusion,
                });
            }
        }
        if let Ok(s) = battle.snapshot() {
            out.queued = s.queued;
            out.residual = s.residual;
        }
        out
    }

    /// The guess for the Pokémon `id` of `side`.
    pub fn mon(&self, side: SideId, id: u8) -> Option<&MonGuess> {
        self.sides[side.index()].mons.iter().find(|m| m.id == id)
    }

    /// The Pokémon whose public row is `row`.
    pub fn of_row(&self, side: SideId, row: u8) -> Option<&MonGuess> {
        self.sides[side.index()].mons.iter().find(|m| m.row == Some(row))
    }
}

/// The player's own facts are in its view, so a guess must not be asked for
/// them: this is where the two meet.
pub(crate) fn own_id(view: &PlayerView<'_>, side: SideId, id: u8) -> Option<usize> {
    (view.me == side).then(|| view.own.mons.iter().position(|m| m.id == id)).flatten()
}
