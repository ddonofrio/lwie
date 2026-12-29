//! Text-only Qwen3.5 rotary rows, key/value cache slots and scalar parity.

pub const HEAD: usize = 256;
pub const ROTARY_PAIRS: usize = 32;
/// Batch verification still compares full FP32 cache and logits.
pub const KV_FP16_ENABLED: bool = cfg!(all(feature = "kv-fp16", not(feature = "batch-verify")));
pub const KV_SLOT_BYTES: usize = 4
    * HEAD
    * if KV_FP16_ENABLED {
        std::mem::size_of::<u16>()
    } else {
        std::mem::size_of::<f32>()
    };
const ROPE_BASE: f32 = 10_000_000.0;

/// One reusable row of (cos, sin) pairs for all layers at this absolute
/// position. The target's 11/11/10 interleaved MRoPE assigns every pair to
/// one of the first three axes, which all use the same text position.
pub fn text_rotation(position: u32) -> [[f32; 2]; ROTARY_PAIRS] {
    std::array::from_fn(|pair| {
        let frequency = ROPE_BASE.powf(-(pair as f32) / ROTARY_PAIRS as f32);
        let (sin, cos) = (position as f32 * frequency).sin_cos();
        [cos, sin]
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSlot {
    /// Bind K and V projections at this offset in their respective buffers.
    pub byte_offset: usize,
    /// Attention reads only this many slots, including the newly written one.
    pub prefix_tokens: u32,
}

impl KvSlot {
    pub fn new(position: usize, capacity: usize) -> Option<Self> {
        if position >= capacity {
            return None;
        }
        capacity.checked_mul(KV_SLOT_BYTES)?;
        Some(Self {
            byte_offset: position.checked_mul(KV_SLOT_BYTES)?,
            prefix_tokens: u32::try_from(position.checked_add(1)?).ok()?,
        })
    }
}

/// Scalar oracle: weighted head-local RMSNorm, then partial split-half RoPE.
pub fn prepare_head(
    head: &mut [f32; HEAD],
    weights: &[f32; HEAD],
    rotation: &[[f32; 2]; ROTARY_PAIRS],
    epsilon: f32,
) {
    let sum: f32 = head.iter().map(|x| x * x).sum();
    let r = (sum / HEAD as f32 + epsilon).sqrt().recip();
    for (x, w) in head.iter_mut().zip(weights) {
        *x = (*x * r) * w;
    }
    for (pair, &[cos, sin]) in rotation.iter().enumerate() {
        let a = head[pair];
        let b = head[pair + ROTARY_PAIRS];
        head[pair] = a * cos - b * sin;
        head[pair + ROTARY_PAIRS] = a * sin + b * cos;
    }
}
