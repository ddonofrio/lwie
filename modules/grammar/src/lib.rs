//! Holds a reply to what its request declares: a JSON format, or calls of its functions.
//!
//! [`Outline`] reads the request. [`Vocabulary::rule`] turns it into a [`Rule`], which says
//! after any beginning of the reply which tokens can follow. `README.md` explains the parts.

pub mod calls;
mod outline;
mod rule;
mod schema;
mod text;

pub use outline::Outline;
pub use rule::{Marks, Rule, Vocabulary};

pub type Result<T> = std::result::Result<T, String>;
