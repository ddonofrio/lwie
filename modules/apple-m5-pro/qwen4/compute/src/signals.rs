//! Counts that let a dispatch start on what the one before it has finished.
//!
//! `../../tails.md` explains which dispatches overlap. [The source](signals.metal)
//! has the functions of the kernels.

/// The functions that kernels which count or wait start with.
pub const SOURCE: &str = include_str!("signals.metal");
/// Columns that share a count.
pub const COUNTED: usize = 128;
/// How often a threadgroup looks before the pass is lost. A look takes about
/// 0.23 µs (Splash, `runtime/metal/MetalBackend.mm:165`), so this is about a
/// quarter of a second.
pub const POLLS: u32 = 1 << 20;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Count, Signals};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::COUNTED;
    use crate::metal::{Buffer, Device, View};
    use std::io;
    use std::sync::atomic::{AtomicU32, Ordering};

    const WORD: usize = size_of::<u32>();

    /// The counts of one kind of output, and what they reach once the dispatches
    /// encoded so far have ended.
    #[derive(Debug)]
    pub struct Count {
        view: View,
        wanted: AtomicU32,
    }

    impl Count {
        /// Where the kernels count.
        pub fn view(&self) -> &View {
            &self.view
        }

        /// Expects a product with `outputs` outputs. Its kernels take the view.
        pub fn expect(&self, outputs: usize) -> &View {
            self.wanted.fetch_add(outputs.min(COUNTED) as u32, Ordering::Relaxed);
            &self.view
        }

        /// Expects `rows` rows whose kernels count each one apart.
        pub fn expect_rows(&self, rows: usize) -> &View {
            self.wanted.fetch_add((rows * COUNTED) as u32, Ordering::Relaxed);
            &self.view
        }

        pub fn wanted(&self) -> u32 {
            self.wanted.load(Ordering::Relaxed)
        }
    }

    /// `Counts` of the source.
    #[derive(Debug)]
    pub struct Signals {
        words: Buffer,
        whole: View,
        /// What the blocks add into the streams.
        pub streams: Count,
        /// The product of `attn_qkv_gate`.
        pub inputs: Count,
        /// The product of `ssm_beta_alpha`.
        pub gates: Count,
        /// The rows that a mix leaves.
        pub mixed: Count,
        /// What the output product of a mixer reads.
        pub gated: Count,
    }

    impl Signals {
        pub fn new(device: &Device) -> io::Result<Self> {
            let words = device.buffer((3 + 16 + 96 + 16 + 32) * WORD)?;
            let count = |first: usize, words_of: usize| {
                io::Result::Ok(Count { view: words.view(first * WORD, words_of * WORD)?, wanted: AtomicU32::new(0) })
            };
            Ok(Self {
                gates: count(2, 1)?, streams: count(3, 16)?, inputs: count(19, 96)?, mixed: count(115, 16)?, gated: count(131, 32)?,
                whole: words.whole(), words,
            })
        }

        pub fn whole(&self) -> &View {
            &self.whole
        }

        /// Starts the counts of a pass. No command may use them.
        pub fn reset(&self) {
            self.words.whole().words().iter().for_each(|word| word.store(0, Ordering::Relaxed));
            [&self.streams, &self.inputs, &self.gates, &self.mixed, &self.gated].into_iter().for_each(|count| count.wanted.store(0, Ordering::Relaxed));
        }

        /// Whether a dispatch gave up its wait. The rows of the pass are then wrong.
        pub fn lost(&self) -> bool {
            self.whole.words()[0].load(Ordering::Acquire) != 0
        }
    }
}
