//! Generates with the speculation loop, and measures it.
//!
//!     cargo run --release --example speculate -- MODEL DRAFT SEQUENCES COUNT [options]
//!
//! MODEL is the first file of the model. DRAFT is the folder of the draft, or
//! `none` for plain steps. SEQUENCES has a line of token IDs for each prompt, and
//! each reply has up to COUNT tokens. Every reply is a line of JSON.
//!
//!     --temperature T  1, the launch's, by default. 0 takes the best token.
//!     --seed N         That of the first visit, a fresh one by default. Each visit adds
//!                      one. It does not make a run repeatable: that takes an `r` arm.
//!     --arms LIST      CUTxCHILDREN, with an `r` behind for `repeatable`. `1x4` by default.
//!                      `+` and a rule after it read experts ahead, as in `1x4+same-block:most=2`.
//!                      The rules are those of `expert_step::ReadAhead`.
//!     --ahead N        Rooms for experts that are read ahead, 1.75 MB each. Every arm
//!                      then has the slots that are left. None by default.
//!     --guesses NAME   Writes what the routes guess and the blocks miss, one file for each
//!                      reply, for the example `read_ahead`. It needs no rooms.
//!     --visits N       Visits of each arm to a prompt, in the order ABBA. 1 by default.
//!     --slots N        Expert slots in place of the plan's.
//!     --image-reserve B  Bytes left for the image model, in place of the plan's.
//!     --row MS --rate T  The first cost of a row and the first tokens per millisecond.
//!     --stops LIST     Tokens that end a reply. None by default.
//!     --prompts LIST  Tokens of each sequence that are its prompt. All by default.
//!     --registers      The same arithmetic for every number of rows, without the matrix
//!                      units. A reply at temperature 0 then has to equal plain steps.
//!     --check          Compares each reply at temperature 0 with plain steps.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The engine needs a Mac with Apple silicon".into())
}
