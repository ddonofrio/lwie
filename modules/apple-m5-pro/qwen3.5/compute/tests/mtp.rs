//! The MTP head's reader, its resident plan, the draft vocabulary variants and
//! the shadow-drafting acceptance statistic. No GPU and no model file.
#![cfg(feature = "mtp")]

#[path = "fixtures/qwen35.rs"]
mod fixture;

use lwie::gguf::{
    Directory, Tensor,
    TensorType::{F32, Q8_0},
};
use lwie::mtp::{self, acceptance, bind_head, read_head, DraftVocab, HeadPlan, HEAD_BYTES};
use std::io::Cursor;

/// The 15 `blk.32.*` tensors of the Qwen3.5-9B MTP head, in file order.
fn head_tensors() -> Vec<(String, Vec<u64>, lwie::gguf::TensorType)> {
    [
        ("nextn.eh_proj.weight", vec![8192, 4096], Q8_0),
        ("nextn.enorm.weight", vec![4096], F32),
        ("nextn.hnorm.weight", vec![4096], F32),
        ("nextn.shared_head_norm.weight", vec![4096], F32),
        ("attn_norm.weight", vec![4096], F32),
        ("attn_q.weight", vec![4096, 8192], Q8_0),
        ("attn_k.weight", vec![4096, 1024], Q8_0),
        ("attn_v.weight", vec![4096, 1024], Q8_0),
        ("attn_q_norm.weight", vec![256], F32),
        ("attn_k_norm.weight", vec![256], F32),
        ("attn_output.weight", vec![4096, 4096], Q8_0),
        ("post_attention_norm.weight", vec![4096], F32),
        ("ffn_gate.weight", vec![4096, 12288], Q8_0),
        ("ffn_up.weight", vec![4096, 12288], Q8_0),
        ("ffn_down.weight", vec![12288, 4096], Q8_0),
    ]
    .into_iter()
    .map(|(n, d, k)| (format!("blk.32.{n}"), d, k))
    .collect()
}

fn bytes(dimensions: &[u64], kind: lwie::gguf::TensorType) -> u64 {
    let values = dimensions.iter().product::<u64>();
    if kind == F32 {
        values * 4
    } else {
        values / 32 * 34
    }
}

/// The trunk's 427 tensors followed by the head's 15, as the grafted file holds them.
fn grafted() -> Directory {
    let mut directory = fixture::directory();
    let mut offset = directory
        .tensors
        .iter()
        .map(|t| t.offset + t.bytes)
        .max()
        .unwrap();
    for (name, dimensions, kind) in head_tensors() {
        let len = bytes(&dimensions, kind);
        directory.tensors.push(Tensor {
            name,
            dimensions,
            kind,
            offset,
            bytes: len,
        });
        offset += len;
    }
    directory
}

#[test]
fn the_head_is_found_by_name_among_the_trunk_tensors() {
    let directory = grafted();
    let head = bind_head(&directory).unwrap();
    assert_eq!(head.eh_proj.name, "blk.32.nextn.eh_proj.weight");
    assert_eq!(head.ffn_down.name, "blk.32.ffn_down.weight");
    assert_eq!(head.tensors().len(), 15);
    assert_eq!(
        head.tensors().iter().map(|t| t.bytes).sum::<u64>(),
        HEAD_BYTES
    );
    assert_eq!(HEAD_BYTES, 258_557_952, "the head's total tensor bytes");
}

#[test]
fn a_missing_head_tensor_is_named() {
    let mut directory = grafted();
    directory
        .tensors
        .retain(|t| t.name != "blk.32.nextn.hnorm.weight");
    let error = bind_head(&directory).err().unwrap().to_string();
    assert!(error.contains("blk.32.nextn.hnorm.weight"), "{error}");
    // A file holding only the trunk has no head at all.
    let error = bind_head(&fixture::directory()).err().unwrap().to_string();
    assert!(error.contains("blk.32."), "{error}");
}

#[test]
fn a_head_tensor_with_the_wrong_shape_or_type_is_named() {
    let mut directory = grafted();
    let k = directory
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.32.attn_k.weight")
        .unwrap();
    k.dimensions = vec![4096, 2048];
    let error = bind_head(&directory).err().unwrap().to_string();
    assert!(error.contains("blk.32.attn_k.weight"), "{error}");

    let mut directory = grafted();
    let norm = directory
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.32.nextn.enorm.weight")
        .unwrap();
    norm.kind = Q8_0;
    let error = bind_head(&directory).err().unwrap().to_string();
    assert!(error.contains("blk.32.nextn.enorm.weight"), "{error}");
}

fn gguf_header(tensors: &[(String, Vec<u64>, lwie::gguf::TensorType)]) -> (Vec<u8>, u64) {
    let mut out = b"GGUF".to_vec();
    let u32 = |out: &mut Vec<u8>, n: u32| out.extend(n.to_le_bytes());
    let u64 = |out: &mut Vec<u8>, n: u64| out.extend(n.to_le_bytes());
    let string = |out: &mut Vec<u8>, text: &str| {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    };
    u32(&mut out, 3);
    u64(&mut out, tensors.len() as u64);
    u64(&mut out, 2);
    string(&mut out, "general.architecture");
    u32(&mut out, 8);
    string(&mut out, "qwen35");
    string(&mut out, "general.file_type");
    u32(&mut out, 4);
    u32(&mut out, 7);
    let mut offset = 0;
    for (name, dimensions, kind) in tensors {
        string(&mut out, name);
        u32(&mut out, dimensions.len() as u32);
        for &d in dimensions {
            u64(&mut out, d);
        }
        u32(&mut out, if *kind == F32 { 0 } else { 8 });
        u64(&mut out, offset);
        offset += (bytes(dimensions, *kind) + 31) & !31;
    }
    let start = ((out.len() as u64) + 31) & !31;
    (out, start + offset)
}

#[test]
fn the_second_file_is_read_through_the_bounded_directory_reader() {
    let (header, len) = gguf_header(&head_tensors());
    let mut reader = Cursor::new(header.clone());
    let directory = read_head(&mut reader, len).unwrap();
    assert_eq!(directory.tensors.len(), 15);
    // Only the directory is read, never the payload.
    assert!(reader.position() <= header.len() as u64);
    // A file that ends before the head's payload is refused.
    assert!(read_head(Cursor::new(header.clone()), len - 1).is_err());
    // A head tensor of the wrong type is refused by name.
    let mut wrong = head_tensors();
    wrong[8].2 = Q8_0;
    wrong[8].1 = vec![256];
    let (header, len) = gguf_header(&wrong);
    let error = read_head(Cursor::new(header), len).unwrap_err().to_string();
    assert!(error.contains("blk.32.attn_q_norm.weight"), "{error}");
}

#[test]
fn the_plan_places_every_head_tensor_once_with_the_trunk_layouts() {
    let directory = grafted();
    let head = bind_head(&directory).unwrap();
    let capacity = 3100;
    let plan = HeadPlan::new(&head, capacity, 1 << 30).unwrap();
    assert_eq!(plan.uploads().len(), 15);
    let lengths = plan.buffer_lengths();
    for upload in plan.uploads() {
        assert!(
            upload.destination.buffer >= 1,
            "buffer 0 holds the head's work ranges"
        );
        assert!(upload.destination.byte_offset % 256 == 0);
        assert!(
            upload.destination.byte_offset + upload.byte_len <= lengths[upload.destination.buffer]
        );
    }
    let split: Vec<_> = plan
        .uploads()
        .iter()
        .filter(|u| u.split_ffn)
        .map(|u| u.source_offset)
        .collect();
    let gate = head.ffn_gate.offset;
    let up = head.ffn_up.offset;
    assert_eq!(
        split,
        if cfg!(feature = "split-ffn") {
            vec![gate, up]
        } else {
            vec![]
        }
    );
    let tiled = plan.uploads().iter().filter(|u| u.tile_down).count();
    assert_eq!(
        tiled,
        usize::from(cfg!(all(
            feature = "ffn-down-tile",
            not(feature = "batch-verify")
        )))
    );

    let work = plan.work();
    let slot = lwie::attention_inputs::KV_SLOT_BYTES;
    assert_eq!(work.key_cache.buffer, 0);
    assert!(work.value_cache.byte_offset >= work.key_cache.byte_offset + capacity * slot);
    let ranges = [
        work.key_cache,
        work.value_cache,
        work.embedding,
        work.concat,
        work.residual,
        work.hidden_out,
        work.pending,
        work.tokens,
        work.no_cutoff,
        work.backlog,
        work.vocab_rows,
        work.vocab_ids,
    ];
    for pair in ranges.windows(2) {
        assert!(pair[0].byte_offset < pair[1].byte_offset);
    }
    assert!(work.backlog.byte_offset + mtp::BACKLOG_ROWS * 4096 * 4 <= lengths[0]);
    // The concatenated input is twice the width; tokens hold every chain of every variant.
    assert!(work.residual.byte_offset - work.concat.byte_offset >= 8192 * 4);
    assert!(
        work.no_cutoff.byte_offset - work.tokens.byte_offset
            >= mtp::MAX_VARIANTS * mtp::MAX_DRAFT * 4
    );
    assert_eq!(
        plan.resident_bytes(),
        lengths.iter().map(|&n| n as u64).sum::<u64>()
    );
    assert!(plan.resident_bytes() >= HEAD_BYTES + 2 * (capacity * slot) as u64);
    // The backlog ring and the per-request draft vocabulary (rows and IDs).
    let backlog =
        (mtp::BACKLOG_ROWS * 4096 * 4 + mtp::CONTEXT_ROWS * (mtp::HIGH_ROW_BYTES + 4)) as u64;
    assert!(plan.resident_bytes() >= HEAD_BYTES + 2 * (capacity * slot) as u64 + backlog);
    assert!(
        plan.resident_bytes() < HEAD_BYTES + 2 * (capacity * slot) as u64 + backlog + (1 << 20)
    );
}

#[test]
fn each_sequence_has_its_own_head_cache_and_work_ranges_and_shares_the_weights() {
    let directory = grafted();
    let head = bind_head(&directory).unwrap();
    let capacity = 3100;
    let one = HeadPlan::new(&head, capacity, 1 << 30).unwrap();
    let mut two = HeadPlan::with_sequences(&head, capacity, 1 << 30, 2).unwrap();
    assert!(HeadPlan::with_sequences(&head, capacity, 1 << 30, 0).is_err());
    assert_eq!(two.sequences(), 2);
    // Sequence 0 is the single-sequence plan's work; the weights are shared.
    let ranges = |w: &mtp::HeadWork| {
        [
            w.key_cache,
            w.value_cache,
            w.embedding,
            w.concat,
            w.residual,
            w.hidden_out,
            w.pending,
            w.tokens,
            w.no_cutoff,
            w.backlog,
            w.vocab_rows,
            w.vocab_ids,
        ]
    };
    assert_eq!(ranges(two.work_of(0).unwrap()), ranges(one.work()));
    assert_eq!(two.uploads().len(), one.uploads().len());
    for (a, b) in two.uploads().iter().zip(one.uploads()) {
        assert_eq!(a.destination, b.destination);
    }
    // Sequence 1's ranges come after every range of sequence 0, in buffer 0.
    let last = ranges(two.work_of(0).unwrap())
        .iter()
        .map(|s| s.byte_offset)
        .max()
        .unwrap();
    for r in ranges(two.work_of(1).unwrap()) {
        assert!(r.buffer == 0 && r.byte_offset > last);
    }
    let extra = two.resident_bytes() - one.resident_bytes();
    // The backlog ring and the per-request draft vocabulary (rows and IDs).
    let backlog =
        (mtp::BACKLOG_ROWS * 4096 * 4 + mtp::CONTEXT_ROWS * (mtp::HIGH_ROW_BYTES + 4)) as u64;
    let slot = lwie::attention_inputs::KV_SLOT_BYTES as u64;
    assert!(
        extra >= 2 * capacity as u64 * slot + backlog
            && extra < 2 * capacity as u64 * slot + backlog + (1 << 20)
    );
    two.select(1).unwrap();
    assert_eq!(ranges(two.work()), ranges(two.work_of(1).unwrap()));
    assert!(two.select(2).is_err());
}

#[test]
fn a_capacity_the_device_cannot_hold_is_refused() {
    let directory = grafted();
    let head = bind_head(&directory).unwrap();
    assert!(HeadPlan::new(&head, 0, 1 << 30).is_err());
    assert!(HeadPlan::new(&head, 3100, 1 << 20).is_err());
}

#[test]
fn draft_vocabulary_variants_parse_and_size_their_launches() {
    let rows = lwie::qwen35::VOCABULARY as u32;
    assert_eq!("exact".parse::<DraftVocab>().unwrap(), DraftVocab::Exact);
    assert_eq!(
        "rows:65536".parse::<DraftVocab>().unwrap(),
        DraftVocab::Rows(65536)
    );
    assert_eq!(
        "high".parse::<DraftVocab>().unwrap(),
        DraftVocab::High(rows)
    );
    assert_eq!(
        "high:131072".parse::<DraftVocab>().unwrap(),
        DraftVocab::High(131072)
    );
    // A vocabulary per request: the first N rows plus the context, N at most half its rows.
    assert_eq!(
        "context:8192".parse::<DraftVocab>().unwrap(),
        DraftVocab::Context(8192)
    );
    assert!("context:8190".parse::<DraftVocab>().is_err());
    assert!(format!("context:{}", mtp::CONTEXT_ROWS)
        .parse::<DraftVocab>()
        .is_err());
    assert_eq!(DraftVocab::Context(8192).rows() as usize, mtp::CONTEXT_ROWS);
    for bad in [
        "",
        "rows",
        "rows:0",
        "rows:6",
        "rows:248324",
        "high:3",
        "fast",
        "rows:-4",
    ] {
        assert!(bad.parse::<DraftVocab>().is_err(), "{bad}");
    }
    assert_eq!(DraftVocab::Exact.rows(), rows);
    assert_eq!(DraftVocab::Rows(65536).rows(), 65536);
    // Bytes of the vocabulary matrix each variant reads per drafted token.
    assert_eq!(DraftVocab::Rows(65536).weight_bytes(), 65536 * 4352);
    assert_eq!(
        DraftVocab::High(rows).weight_bytes(),
        u64::from(rows) * 128 * 18
    );
    assert_eq!(DraftVocab::Exact.weight_bytes(), u64::from(rows) * 4352);
    // Argmax tiles of 512 scores cover the scored rows.
    assert_eq!(DraftVocab::Rows(65536).argmax_tiles(), 128);
    assert_eq!(DraftVocab::Exact.argmax_tiles(), 485);
    assert_eq!(DraftVocab::Rows(1028).argmax_tiles(), 3);
    assert_eq!(
        DraftVocab::parse_list("exact,rows:65536,high")
            .unwrap()
            .len(),
        3
    );
    assert!(DraftVocab::parse_list("exact,exact,exact,exact,exact").is_err());
    assert!(DraftVocab::parse_list("").is_err());
}

#[test]
fn acceptance_follows_the_speculative_loop_over_recorded_drafts() {
    // Output o_0..o_5; D_j was drafted right after o_j and guesses o_{j+1}...
    let prompt = [7, 8];
    let output = [10, 11, 12, 13, 14, 15];
    let drafts = vec![
        vec![11, 12, 99], // D_0: two right, then wrong
        vec![12, 13, 14], // D_1 (never an anchor at n=3)
        vec![99, 0, 0],   // D_2
        vec![14, 15, 0],  // D_3
        vec![99, 0, 0],   // D_4
        vec![0, 0, 0],    // D_5: nothing follows o_5
    ];
    let a = acceptance(&prompt, &output, &drafts, 3).unwrap();
    // Raw per-position match over all steps, wherever the target exists.
    assert_eq!(a.matched, vec![(3, 5), (3, 4), (1, 3)]);
    // n = 1: D_0 keeps 1 -> anchor o_2; D_2 keeps 0 -> anchor o_3; D_3 keeps 1 -> done.
    let one = &a.loops[0];
    assert_eq!((one.passes, one.emitted, one.accepted), (3, 5, 2));
    // n = 3: D_0 keeps 2 -> anchor o_3; D_3 keeps 2 (o_4, o_5) -> done.
    let three = &a.loops[2];
    assert_eq!((three.passes, three.emitted, three.accepted), (2, 5, 3));
    assert!((a.tokens_per_pass(3) - 2.5).abs() < 1e-12);
    // Per-position acceptance of the n = 3 loop, as the share of passes whose
    // i-th proposal was accepted: both passes took position 1, the first
    // took position 2, none took position 3 (the second pass was cut to the
    // one proposal the two tokens left allow).
    assert_eq!(a.accepted_by_position(3), vec![1.0, 0.5, 0.0]);
    // A draft list that does not cover the output is refused.
    assert!(acceptance(&prompt, &output, &drafts[..5], 3).is_err());
}

#[test]
fn the_same_trunk_accepts_only_a_complete_and_valid_optional_prediction_head() {
    let dir = grafted();
    assert_eq!(lwie::qwen35::bind(&dir).unwrap().layers.len(), 32);
    let mut partial = grafted();
    partial.tensors.pop();
    assert!(lwie::qwen35::bind(&partial).is_err());
    let mut malformed = grafted();
    malformed.tensors.last_mut().unwrap().kind = F32;
    assert!(lwie::qwen35::bind(&malformed).is_err());
    let mut extra = grafted();
    extra.tensors.last_mut().unwrap().name = "blk.32.spare.weight".into();
    assert!(lwie::qwen35::bind(&extra).is_err());
}
