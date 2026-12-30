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
//!     --arms LIST      CUTxCHILDREN or CUTxCHILDRENxROWS, `1x4` by default, with up
//!                      to 16 rows. `+N` behind it copies guesses after a match of N
//!                      tokens or more. Letters behind that add: `r` for `repeatable`, `s`
//!                      to draw from the odds of the draft as they are, `z` to judge
//!                      sampled guesses as at temperature 0, `w` to check every row that
//!                      the tree has, `p` for a profile of the cycles, `a` to copy before
//!                      the text shows that it repeats, `l` to let the draft guess from a
//!                      list and `k` from Splash's ranges, at every temperature, and `q`
//!                      to leave out the small reads of `--awake`.
//!                      `@` and a rule after all that read experts ahead, as in
//!                      `1x4@next-block:misses=4:first=256`, which stops after 256 tokens.
//!                      The rules are those of `expert_step::ReadAhead`. The engine's own,
//!                      `next-block:most=2:misses=4:first=256`, needs its name too. An arm without one
//!                      runs the routes without guesses, also beside arms that have one.
//!     --replays N      Cycles that a profile runs again, 128 by default.
//!     --uses FILE      Fills the store by the uses of earlier replies.
//!     --learn          Adds every reply to that file, or makes it.
//!     --awake US       Microseconds between the small reads that keep the SSD awake. 0 for none.
//!     --guesses NAME   Writes what the routes guess and the blocks miss, one file for each
//!                      reply, for the example `read_ahead`.
//!     --visits N       Visits of each arm to a prompt, in the order ABBA. 1 by default.
//!     --slots N        Expert slots in place of the plan's.
//!     --stream-embedding  Reads the rows of the token embedding from the file.
//!     --stream-draft   Reads the rows of the draft's two tables from their file.
//!     --rests LIST     After the replies, rests of so many seconds without a command, and the
//!                      first steps after each. An `n` behind one leaves out the requests that
//!                      keep the memory resident. It also loads the tokenizer and prints the
//!                      process part of the memory plan.
//!     --image-reserve B  Bytes left for the image model, in place of the plan's.
//!     --row MS --rate T  One time for every row in place of the table, and the first tokens per millisecond.
//!     --stops LIST     Tokens that end a reply. None by default.
//!     --prompts LIST  Tokens of each sequence that are its prompt. All by default.
//!     --registers      The same arithmetic for every number of rows, without the matrix
//!                      units. A reply at temperature 0 then differs from plain steps by
//!                      the last bits of the recurrent step only.
//!     --check          Compares each reply at temperature 0 with plain steps, and those
//!                      with plain steps that sum in another order.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod profile;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod rest;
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
