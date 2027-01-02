//! PokeRL's Rust side, on top of [pikapro](https://github.com/spedr/pikapro-engine):
//!
//! * [`rebuild`]: makes a playable battle from what one player has seen and
//!   a guess at the rest, which is what a search needs.
//! * [`damage`]: Showdown's damage formula on plain facts, for the model's
//!   inputs.
//! * [`facts`]: those facts, read from a battle.
//! * [`clues`]: what a foe's hidden item, ability and stats must be for the
//!   battle to have gone as it did.
//! * [`worlds`]: guesses whole battles that fit what one player has seen.
//! * [`search`]: plays choices out in those, for a search.
//! * [`live`]: reads a real battle's text for it.

pub mod clues;
pub mod damage;
pub mod encode;
pub mod facts;
pub mod guess;
pub mod ledger;
pub mod live;
pub mod rebuild;
pub mod search;
pub mod sets;
pub mod worlds;

pub use guess::{Guess, MonGuess, SideGuess};
pub use ledger::{Ledger, Past};
pub use rebuild::{Unsupported, rebuild};
