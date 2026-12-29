use lwie::attention_dispatch::{
    AttentionDispatch, AttentionPath, Encoder, Kernel, MatrixReader, Slice, Weights, Workspace,
};
use std::io;

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Dispatch(Kernel, u32, u32, Vec<Slice>, Option<(usize, Vec<u8>)>),
    Barrier,
}

#[derive(Default)]
struct Log(Vec<Call>);
impl Encoder for Log {
    fn dispatch(
        &mut self,
        k: Kernel,
        groups: u32,
        lanes: u32,
        buffers: &[Slice],
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        self.0.push(Call::Dispatch(
            k,
            groups,
            lanes,
            buffers.to_vec(),
            inline.map(|(i, b)| (i, b.to_vec())),
        ));
        Ok(())
    }
    fn buffer_barrier(&mut self) -> io::Result<()> {
        self.0.push(Call::Barrier);
        Ok(())
    }
}

fn buf(buffer: usize) -> Slice {
    at(buffer, 0)
}
fn at(buffer: usize, byte_offset: usize) -> Slice {
    Slice {
        buffer,
        byte_offset,
    }
}
fn fixture() -> (Weights, Workspace) {
    (
        Weights {
            query_gate: buf(1),
            key: buf(2),
            value: buf(3),
            query_norm: buf(4),
            key_norm: buf(5),
            output: buf(6),
        },
        Workspace {
            input: buf(7),
            query_gate: buf(8),
            key_cache: at(9, 256),
            value_cache: at(10, 512),
            rotation_table: at(11, 256),
            mixed: buf(12),
            output: buf(13),
            #[cfg(feature = "attention-chunked")]
            partials: at(14, 1024),
        },
    )
}

#[test]
fn two_positions_bind_the_current_slot_and_preserve_the_base_cache_addresses() {
    use lwie::attention_inputs::{KV_FP16_ENABLED, KV_SLOT_BYTES};
    use Call::{Barrier, Dispatch};
    use Kernel::{Attention, PrepareHeads, Q8MatVec};
    let (weights, work) = fixture();
    let epsilon = 1e-6_f32;
    let mut plan = AttentionDispatch::new(3, epsilon).unwrap();
    plan.set_attention_path(AttentionPath::Legacy).unwrap();
    let mut log = Log::default();
    for position in 0..2 {
        let start = log.0.len();
        plan.encode(&mut log, &weights, &work, position).unwrap();
        let k = at(9, 256 + KV_SLOT_BYTES * position);
        let v = at(10, 512 + KV_SLOT_BYTES * position);
        let params = |rows: u32| Some((3, [rows.to_le_bytes(), 128_u32.to_le_bytes()].concat()));
        let actual = &log.0[start..];
        #[allow(unused_mut)]
        let mut expected = vec![
            Dispatch(
                Q8MatVec,
                2048,
                128,
                vec![buf(1), buf(7), buf(8)],
                params(8192),
            ),
            Dispatch(Q8MatVec, 256, 128, vec![buf(2), buf(7), k], params(1024)),
            Dispatch(Q8MatVec, 256, 128, vec![buf(3), buf(7), v], params(1024)),
            Barrier,
            Dispatch(
                PrepareHeads,
                20,
                32,
                vec![buf(8), k, buf(4), buf(5), at(11, 256 + 256 * position)],
                Some((5, epsilon.to_le_bytes().to_vec())),
            ),
            Barrier,
            Dispatch(
                Attention,
                4,
                128,
                vec![buf(8), at(9, 256), at(10, 512), buf(12)],
                Some((4, ((position + 1) as u32).to_le_bytes().to_vec())),
            ),
            Barrier,
            Dispatch(
                Q8MatVec,
                1024,
                128,
                vec![buf(6), buf(12), buf(13)],
                params(4096),
            ),
            Barrier,
        ];
        #[cfg(feature = "kv-fp16")]
        if KV_FP16_ENABLED {
            expected[1] = Dispatch(
                Q8MatVec,
                256,
                128,
                vec![buf(2), buf(7), buf(13)],
                params(1024),
            );
            expected[2] = Dispatch(
                Q8MatVec,
                256,
                128,
                vec![buf(3), buf(7), buf(12)],
                params(1024),
            );
            expected[4] = Dispatch(
                PrepareHeads,
                20,
                32,
                vec![
                    buf(8),
                    buf(13),
                    buf(4),
                    buf(5),
                    at(11, 256 + 256 * position),
                ],
                Some((5, epsilon.to_le_bytes().to_vec())),
            );
            expected[6] = Dispatch(
                Kernel::AttentionF16,
                4,
                128,
                vec![buf(8), at(9, 256), at(10, 512), buf(12)],
                Some((4, ((position + 1) as u32).to_le_bytes().to_vec())),
            );
            expected.splice(
                6..6,
                [
                    Dispatch(
                        Kernel::PackKvF16,
                        2,
                        128,
                        vec![buf(13), buf(12), k, v],
                        None,
                    ),
                    Barrier,
                ],
            );
        }
        let _ = KV_FP16_ENABLED;
        assert_eq!(actual, expected);
    }
}

#[test]
fn invalid_position_and_overflow_do_not_encode_any_work() {
    let (weights, mut work) = fixture();
    let plan = AttentionDispatch::new(2, 1e-6).unwrap();
    let mut log = Log::default();
    assert!(plan.encode(&mut log, &weights, &work, 2).is_err());
    work.key_cache.byte_offset = usize::MAX - 3;
    assert!(plan.encode(&mut log, &weights, &work, 1).is_err());
    assert!(log.0.is_empty());
    assert!(AttentionDispatch::new(0, 1e-6).is_err());
    assert!(AttentionDispatch::new(2, f32::NAN).is_err());
}

#[test]
fn chunked_path_requires_its_feature() {
    let mut plan = AttentionDispatch::new(3, 1e-6).unwrap();
    assert_eq!(
        plan.set_attention_path(AttentionPath::Chunked).is_ok(),
        cfg!(feature = "attention-chunked")
    );
}

/// Kernel A covers every chunk and K/V head of the visible prefix; kernel B
/// follows only once the prefix spans more than one chunk.
#[cfg(feature = "attention-chunked")]
#[test]
fn chunked_reader_launches_one_group_per_chunk_and_head_and_merges_past_one_chunk() {
    use lwie::{attention_inputs::KV_FP16_ENABLED, metal::ATTENTION_CHUNK};
    let (weights, work) = fixture();
    let c = ATTENTION_CHUNK as usize;
    let mut plan = AttentionDispatch::new(3 * c + 1, 1e-6).unwrap();
    plan.set_matrix_reader(MatrixReader::Off).unwrap();
    // The default reader runs the split kernels (bit-identical to the serial ones).
    let reader = if KV_FP16_ENABLED {
        Kernel::AttentionChunksSplitF16
    } else {
        Kernel::AttentionChunksSplit
    };
    let partials = at(14, 1024);
    for (position, chunks) in [(0, 1), (c - 1, 1), (c, 2), (2 * c, 3), (3 * c, 4)] {
        let mut log = Log::default();
        plan.encode(&mut log, &weights, &work, position).unwrap();
        let tokens = (position + 1) as u32;
        let params = [tokens.to_le_bytes(), 1_u32.to_le_bytes()].concat();
        let start = log
            .0
            .iter()
            .position(|call| matches!(call, Call::Dispatch(k, ..) if *k == reader))
            .unwrap();
        let mut expected = vec![
            Call::Dispatch(
                reader,
                4 * chunks,
                128,
                vec![buf(8), at(9, 256), at(10, 512), buf(12), partials],
                Some((5, params.clone())),
            ),
            Call::Barrier,
        ];
        if chunks > 1 {
            expected.push(Call::Dispatch(
                Kernel::AttentionMergeSplit,
                16 * 4,
                64,
                vec![buf(8), partials, buf(12)],
                Some((3, params.clone())),
            ));
            expected.push(Call::Barrier);
        }
        assert_eq!(
            &log.0[start..start + expected.len()],
            &expected[..],
            "position {position}"
        );
        assert!(matches!(
            log.0[start + expected.len()],
            Call::Dispatch(Kernel::Q8MatVec, ..)
        ));
        assert!(!log
            .0
            .iter()
            .any(|call| matches!(call, Call::Dispatch(Kernel::Attention, ..))));
    }
}

/// n rows in one launch: kernel A covers every row, chunk and K/V head up to
/// the block's last position; kernel B runs once the last row spans more than
/// one chunk. Invalid row counts and blocks past the capacity encode nothing.
#[cfg(feature = "attention-chunked")]
#[test]
fn chunked_rows_launch_every_row_chunk_and_head_of_the_block() {
    use lwie::{
        attention_dispatch::ATTENTION_MAX_ROWS, attention_inputs::KV_FP16_ENABLED,
        metal::ATTENTION_CHUNK,
    };
    let (_, work) = fixture();
    let c = ATTENTION_CHUNK as usize;
    let capacity = 3000;
    let mut plan = AttentionDispatch::new(capacity, 1e-6).unwrap();
    plan.set_matrix_reader(MatrixReader::Off).unwrap();
    // The default reader runs the split kernels (bit-identical to the serial ones).
    let reader = if KV_FP16_ENABLED {
        Kernel::AttentionChunksSplitF16
    } else {
        Kernel::AttentionChunksSplit
    };
    let (queries, outputs, partials) = (buf(20), buf(21), at(14, 1024));
    for (start, rows) in [
        (0, 1),
        (0, 2),
        (10, 4),
        (c - 2, 4),
        (c, 8),
        (c - 8, 8),
        (capacity - 8, 8),
    ] {
        let mut log = Log::default();
        plan.encode_chunked_rows(&mut log, &work, queries, outputs, start, rows)
            .unwrap();
        let chunks = (start + rows).div_ceil(c) as u32;
        let params = [
            ((start + 1) as u32).to_le_bytes(),
            (rows as u32).to_le_bytes(),
        ]
        .concat();
        let mut expected = vec![
            Call::Dispatch(
                reader,
                rows as u32 * chunks * 4,
                128,
                vec![queries, at(9, 256), at(10, 512), outputs, partials],
                Some((5, params.clone())),
            ),
            Call::Barrier,
        ];
        if chunks > 1 {
            expected.push(Call::Dispatch(
                Kernel::AttentionMergeSplit,
                rows as u32 * 16 * 4,
                64,
                vec![queries, partials, outputs],
                Some((3, params.clone())),
            ));
            expected.push(Call::Barrier);
        }
        assert_eq!(log.0, expected, "start {start}, rows {rows}");
    }
    let mut log = Log::default();
    for (start, rows) in [
        (0, 0),
        (0, ATTENTION_MAX_ROWS + 1),
        (capacity - 7, 8),
        (usize::MAX, 1),
    ] {
        assert!(
            plan.encode_chunked_rows(&mut log, &work, queries, outputs, start, rows)
                .is_err(),
            "{start} {rows}"
        );
    }
    assert!(log.0.is_empty());
}

#[test]
fn matrix_reader_parses_and_requires_its_feature_and_the_fp16_cache() {
    use lwie::attention_inputs::KV_FP16_ENABLED;
    let supported = cfg!(feature = "attention-matrix") && KV_FP16_ENABLED;
    assert_eq!("off".parse::<MatrixReader>().unwrap(), MatrixReader::Off);
    assert_eq!(
        "auto".parse::<MatrixReader>().unwrap(),
        MatrixReader::auto()
    );
    assert_eq!(
        "always".parse::<MatrixReader>().unwrap().chunked_rows(0, 8),
        0
    );
    assert_eq!(
        "from:100"
            .parse::<MatrixReader>()
            .unwrap()
            .chunked_rows(96, 8),
        3
    );
    assert_eq!(
        "from:100"
            .parse::<MatrixReader>()
            .unwrap()
            .chunked_rows(99, 1),
        0
    );
    // auto and lanes: leave one-row launches to the chunked reader.
    assert_eq!(
        "lanes:100"
            .parse::<MatrixReader>()
            .unwrap()
            .chunked_rows(96, 8),
        3
    );
    assert_eq!(
        "lanes:100"
            .parse::<MatrixReader>()
            .unwrap()
            .chunked_rows(99, 1),
        1
    );
    assert_eq!(
        "lanes:100"
            .parse::<MatrixReader>()
            .unwrap()
            .chunked_rows(99, 2),
        0
    );
    assert_eq!(MatrixReader::auto().chunked_rows(1 << 20, 1), 1);
    assert_eq!(MatrixReader::auto().chunked_rows(1 << 20, 2), 0);
    for bad in ["from:0", "from:", "lanes:0", "lanes:", "on", "chunked"] {
        assert!(bad.parse::<MatrixReader>().is_err(), "{bad}");
    }
    assert_eq!(
        MatrixReader::default(),
        if supported {
            MatrixReader::auto()
        } else {
            MatrixReader::Off
        }
    );
    let mut plan = AttentionDispatch::new(8, 1e-6).unwrap();
    assert_eq!(
        plan.set_matrix_reader(MatrixReader::auto()).is_ok(),
        supported
    );
    assert!(plan.set_matrix_reader(MatrixReader::Off).is_ok());
}

/// Each row takes the reader its own visible length selects: a lane that
/// crosses the threshold launches its first rows on the chunked reader and
/// the rest, with their queries and outputs offset by row, on the matrix
/// reader, one group per span and K/V head, merged once a row spans more
/// than one span.
#[cfg(feature = "attention-matrix")]
#[test]
fn matrix_rows_take_the_reader_of_their_own_length() {
    use lwie::{
        attention_dispatch::{attention_spans, matrix_kernel},
        metal::ATTENTION_SPAN,
    };
    let (_, work) = fixture();
    let s = ATTENTION_SPAN as usize;
    let capacity = 3 * s + 64;
    let mut plan = AttentionDispatch::new(capacity, 1e-6).unwrap();
    let from = s + 3;
    plan.set_matrix_reader(format!("from:{from}").parse().unwrap())
        .unwrap();
    let mut chunked_only = AttentionDispatch::new(capacity, 1e-6).unwrap();
    chunked_only.set_matrix_reader(MatrixReader::Off).unwrap();
    let (queries, outputs, partials) = (buf(20), buf(21), at(14, 1024));
    assert_eq!(matrix_kernel(1), Kernel::AttentionMatrix8);
    assert_eq!(matrix_kernel(2), Kernel::AttentionMatrix8);
    assert_eq!(matrix_kernel(3), Kernel::AttentionMatrix16);
    assert_eq!(matrix_kernel(4), Kernel::AttentionMatrix16);
    assert_eq!(matrix_kernel(8), Kernel::AttentionMatrix32);
    assert_eq!(
        (
            attention_spans(1),
            attention_spans(s as u32),
            attention_spans(s as u32 + 1)
        ),
        (1, 1, 2)
    );
    // (start, rows): all chunked, crossing (rows 0..3 chunked), all matrix, deep.
    for (start, rows) in [
        (10, 4),
        (s - 2, 8),
        (s + 2, 1),
        (s + 2, 4),
        (3 * s - 8, 8),
        (from - 1, 2),
    ] {
        let mut log = Log::default();
        plan.encode_chunked_rows(&mut log, &work, queries, outputs, start, rows)
            .unwrap();
        let chunked = (from).saturating_sub(start + 1).min(rows);
        // The chunked rows launch exactly as a plan without the matrix reader launches them.
        let mut expected = Log::default();
        if chunked > 0 {
            chunked_only
                .encode_chunked_rows(&mut expected, &work, queries, outputs, start, chunked)
                .unwrap();
        }
        let mut expected = expected.0;
        if chunked < rows {
            let (first, n) = (start + chunked, rows - chunked);
            let spans = attention_spans((first + n) as u32);
            let (q, o) = (at(20, chunked * 32768), at(21, chunked * 16384));
            let params = [((first + 1) as u32).to_le_bytes(), (n as u32).to_le_bytes()].concat();
            expected.push(Call::Dispatch(
                matrix_kernel(n),
                spans * 4,
                128,
                vec![q, at(9, 256), at(10, 512), o, partials],
                Some((5, params.clone())),
            ));
            if spans > 1 {
                expected.push(Call::Barrier);
                expected.push(Call::Dispatch(
                    Kernel::AttentionMatrixMerge,
                    n as u32 * 16,
                    64,
                    vec![q, partials, o],
                    Some((3, params)),
                ));
            }
            expected.push(Call::Barrier);
        }
        assert_eq!(log.0, expected, "start {start}, rows {rows}");
    }
    // auto (lanes:2048): a one-row launch stays on the chunked reader, a lane of two goes to the matrix reader.
    let deep = AttentionDispatch::new(4096, 1e-6).unwrap();
    let (mut one, mut reference) = (Log::default(), Log::default());
    deep.encode_chunked_rows(&mut one, &work, queries, outputs, 3000, 1)
        .unwrap();
    let mut off = AttentionDispatch::new(4096, 1e-6).unwrap();
    off.set_matrix_reader(MatrixReader::Off).unwrap();
    off.encode_chunked_rows(&mut reference, &work, queries, outputs, 3000, 1)
        .unwrap();
    assert_eq!(one.0, reference.0);
    let mut two = Log::default();
    deep.encode_chunked_rows(&mut two, &work, queries, outputs, 3000, 2)
        .unwrap();
    assert!(matches!(
        two.0[0],
        Call::Dispatch(Kernel::AttentionMatrix8, ..)
    ));
    // Every row on the matrix reader from position 0.
    plan.set_matrix_reader(MatrixReader::From(std::num::NonZeroU32::MIN))
        .unwrap();
    let mut log = Log::default();
    plan.encode_chunked_rows(&mut log, &work, queries, outputs, 0, 2)
        .unwrap();
    assert!(matches!(
        log.0[0],
        Call::Dispatch(Kernel::AttentionMatrix8, 4, 128, ..)
    ));
    assert_eq!(log.0.len(), 2);
}

#[test]
fn prefill_attention_choice_parses_and_starts_the_block_products_at_its_threshold() {
    use lwie::attention_dispatch::PrefillAttention;
    use std::num::NonZeroU32;
    assert_eq!(
        "query".parse::<PrefillAttention>().unwrap(),
        PrefillAttention::Query
    );
    assert_eq!(
        "block".parse::<PrefillAttention>().unwrap(),
        PrefillAttention::Block
    );
    assert_eq!(
        "auto".parse::<PrefillAttention>().unwrap(),
        PrefillAttention::default()
    );
    assert_eq!(
        "auto:500".parse::<PrefillAttention>().unwrap(),
        PrefillAttention::Auto(NonZeroU32::new(500).unwrap())
    );
    for bad in ["", "auto:0", "auto:", "Block", "on"] {
        assert!(bad.parse::<PrefillAttention>().is_err(), "{bad}");
    }
    let auto = PrefillAttention::default();
    assert!(!auto.block(PrefillAttention::DEFAULT_THRESHOLD - 1));
    assert!(auto.block(PrefillAttention::DEFAULT_THRESHOLD));
    assert!(PrefillAttention::Block.block(1) && !PrefillAttention::Query.block(u32::MAX));
}
