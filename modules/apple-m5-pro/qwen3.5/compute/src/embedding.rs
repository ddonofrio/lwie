//! Gather and unpack Q8_0 embedding rows on the device.
use crate::{
    metal::{Encoder, Kernel, Slice},
    q8::{Q8_BYTES, Q8_VALUES},
    qwen35::{VOCABULARY, WIDTH},
};
use std::io;

const ROW_BYTES: usize = WIDTH as usize / Q8_VALUES * Q8_BYTES;

pub fn encode(
    encoder: &mut impl Encoder,
    weights: Slice,
    hidden: Slice,
    token: u32,
) -> io::Result<()> {
    let row = embedding_row(weights, token)?;
    encoder.dispatch(Kernel::Embedding, 32, 128, &[row, hidden], None)
}

/// The row remains packed in the resident table; its stride is 4,352 bytes.
pub fn embedding_row(mut weights: Slice, token: u32) -> io::Result<Slice> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid embedding token or offset",
        )
    };
    if u64::from(token) >= VOCABULARY {
        return Err(invalid());
    }
    let stride = (token as usize)
        .checked_mul(ROW_BYTES)
        .ok_or_else(invalid)?;
    weights.byte_offset = weights
        .byte_offset
        .checked_add(stride)
        .ok_or_else(invalid)?;
    // Validate the exclusive end as well as the start.
    weights
        .byte_offset
        .checked_add(ROW_BYTES)
        .ok_or_else(invalid)?;
    Ok(weights)
}

/// Gather live rows in order. A restored layer-zero projection or a head
/// feed only needs the residual. Otherwise write the initial RMS as well.
#[cfg(all(
    feature = "prefill-blocked",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) fn encode_rows<const ROWS: usize>(
    e: &mut impl Encoder,
    table: Slice,
    hidden: Slice,
    tokens: &[u32],
    norm: Option<(Slice, Slice)>,
) -> io::Result<()> {
    const {
        assert!(ROWS > 0 && ROWS <= crate::metal::EMBED_ROWS);
    }
    for &id in tokens {
        embedding_row(table, id)?;
    }
    let mut bytes = [[0u8; 4]; ROWS];
    for (batch, ids) in tokens.chunks(ROWS).enumerate() {
        for (dst, id) in bytes.iter_mut().zip(ids) {
            *dst = id.to_le_bytes();
        }
        let indices = bytes[..ids.len()].as_flattened();
        let start = |s: Slice| Slice {
            byte_offset: s.byte_offset + batch * ROWS * WIDTH as usize * 4,
            ..s
        };
        let n = ids.len() as u32;
        if let Some((weights, normalized)) = norm {
            e.dispatch(
                Kernel::PrefillEmbedNorm,
                n,
                256,
                &[table, start(hidden), weights, start(normalized)],
                Some((4, indices)),
            )?;
        } else {
            e.dispatch(
                Kernel::PrefillEmbed,
                n * 32,
                128,
                &[table, start(hidden)],
                Some((2, indices)),
            )?;
        }
    }
    e.buffer_barrier()
}
