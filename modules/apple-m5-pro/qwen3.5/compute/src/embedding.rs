//! Gather and unpack Q8_0 embedding rows on the device.
use crate::{
    embedding_table::EmbeddingTable,
    metal::{Encoder, Kernel, Slice},
    q8::{Q8_BYTES, Q8_VALUES},
    qwen35::{VOCABULARY, WIDTH},
};
use std::io;

pub(crate) const ROW_BYTES: usize = WIDTH as usize / Q8_VALUES * Q8_BYTES;

pub fn encode(
    encoder: &mut impl Encoder,
    table: &EmbeddingTable,
    hidden: Slice,
    token: u32,
) -> io::Result<()> {
    let mut at = [token];
    let weights = table.locate(&mut at)?;
    let row = embedding_row(weights, at[0])?;
    encoder.dispatch(Kernel::Embedding, 32, 128, &[row, hidden], None)
}

/// The row remains packed in the table; its stride is 4,352 bytes.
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
    table: &EmbeddingTable,
    hidden: Slice,
    tokens: &[u32],
    norm: Option<(Slice, Slice)>,
) -> io::Result<()> {
    const {
        assert!(ROWS > 0 && ROWS <= crate::metal::EMBED_ROWS);
    }
    for &id in tokens {
        embedding_row(table.whole(), id)?;
    }
    let mut bytes = [[0u8; 4]; ROWS];
    let mut rows = [0; ROWS];
    for (batch, ids) in tokens.chunks(ROWS).enumerate() {
        let rows = &mut rows[..ids.len()];
        rows.copy_from_slice(ids);
        let table = table.locate(rows)?;
        for (dst, id) in bytes.iter_mut().zip(rows) {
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

#[cfg(all(
    test,
    feature = "prefill-blocked",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod tests {
    use super::*;
    use crate::embedding_table::EmbeddingTable;

    /// Without its memory a mapped table holds nothing, so a dispatch must
    /// bind the whole table and keep the token IDs.
    #[test]
    fn rows_that_are_not_held_are_read_from_the_whole_table() {
        #[derive(Default)]
        struct Record(Vec<(Slice, Vec<u8>)>);
        impl Encoder for Record {
            fn dispatch(
                &mut self,
                _: Kernel,
                _: u32,
                _: u32,
                bindings: &[Slice],
                inline: Option<(usize, &[u8])>,
            ) -> io::Result<()> {
                self.0.push((
                    bindings[0],
                    inline.map_or(Vec::new(), |(_, bytes)| bytes.to_vec()),
                ));
                Ok(())
            }
            fn buffer_barrier(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let at = |buffer, byte_offset| Slice {
            buffer,
            byte_offset,
        };
        let table = EmbeddingTable::mapped(at(9, 32), at(7, 0), at(8, 0));
        let mut record = Record::default();
        encode(&mut record, &table, at(1, 0), 200_000).unwrap();
        encode_rows::<4>(&mut record, &table, at(1, 0), &[200_000, 3], None).unwrap();
        assert_eq!(record.0[0].0, at(9, 32 + 200_000 * ROW_BYTES));
        assert_eq!(
            record.0[1],
            (
                at(9, 32),
                [200_000u32.to_le_bytes(), 3u32.to_le_bytes()].concat()
            )
        );
    }
}
