//! PokeRL's Rust side, on top of [pikapro](https://github.com/spedr/pikapro-engine):
//!
//! * [`rebuild`]: makes a playable battle from what one player has seen and
//!   a guess at the rest, which is what a search needs.
//! * [`damage`]: Showdown's damage formula on plain facts, for the model's
//!   inputs.
//! * [`facts`]: those facts, read from a battle.

pub mod damage;
pub mod encode;
pub mod facts;
pub mod guess;
pub mod ledger;
pub mod rebuild;
pub mod sets;

pub use guess::{Guess, MonGuess, SideGuess};
pub use ledger::{Ledger, Past};
pub use rebuild::{Unsupported, rebuild};
