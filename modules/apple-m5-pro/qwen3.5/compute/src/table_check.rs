//! Device check: the token table left in the file gives the bits of the table
//! loaded into resident memory.

use super::*;
use std::{env, fs::File, io::BufReader, time::Instant};

/// A file that offers no mapping, so the table loads as any other weight.
struct Unmapped(BufReader<File>);

impl Read for Unmapped {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.0.read(buffer)
    }
}
impl Seek for Unmapped {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.0.seek(to)
    }
}
impl ModelSource for Unmapped {}

/// What a request leaves: its hidden state after the prompt, its reply, and
/// the passes and drafts that wrote it.
type Reply = (Vec<f32>, Vec<u32>, String);

fn replies(mapped: bool, prompts: &[Vec<u32>], tokens: usize) -> Vec<Reply> {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let reader = BufReader::new(file);
    let capacity = prompts.iter().map(Vec::len).max().unwrap() + tokens + 32;
    let start = Instant::now();
    let mut model = if mapped {
        NativeModel::load(reader, size, capacity)
    } else {
        NativeModel::load(Unmapped(reader), size, capacity)
    }
    .unwrap();
    println!(
        "TABLE mapped={mapped} load_ms={:.0}",
        start.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(model.bindings.embedding.held_rows().is_some(), mapped);
    model.enable_speculation().unwrap();
    let mut head = mtp::MtpHead::load(
        &model,
        env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
    )
    .unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16_384)])
        .unwrap();
    model.set_fp16_prefill(true).unwrap();
    prompts.iter().map(|prompt| {
        model.reset().unwrap();
        let start = Instant::now();
        let first = mtp::prefill_with_head(&mut model, &mut head, prompt).unwrap();
        let prefill = start.elapsed();
        let hidden = model.read_normalized().unwrap();
        let start = Instant::now();
        let (ids, stats) = mtp::generate_mtp(&mut model, &mut head, prompt, first, tokens, u32::MAX, mtp::CatchUp::Lazy).unwrap();
        println!("TABLE mapped={mapped} prompt={} held={:?} prefill_ms={:.1} reply_ms={:.1} vocabulary={:?}", prompt.len(),
            model.bindings.embedding.held_rows(), prefill.as_secs_f64() * 1e3, start.elapsed().as_secs_f64() * 1e3, head.vocab_state());
        (hidden, ids, format!("{:?} {:?} {:?} {:?}", stats.passes, stats.lookup, stats.head, stats.drafted))
    }).collect()
}

/// Code, then prompts of rare tokens: one whose drafts leave the listed
/// vocabulary, one that fills the resident rows, and the first one again
/// after the trim. Run the two sides one after the other, one model at a time.
#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn a_mapped_table_leaves_the_bits_of_a_resident_one() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let data = gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap();
    let code = crate::text::encode(
        &crate::bpe::ByteBpe::from_gguf(data).unwrap(),
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap();
    // Every token of the vocabulary's end is new to the listed one.
    let rare = |n: usize| (0..n as u32).map(|i| 100_000 + i * 7).collect::<Vec<_>>();
    let prompts = [
        code[..9].to_vec(),
        code.clone(),
        rare(1_500),
        rare(17_000),
        code,
    ];
    let mapped = replies(true, &prompts, 256);
    let resident = replies(false, &prompts, 256);
    for (i, (a, b)) in mapped.iter().zip(&resident).enumerate() {
        assert!(
            a.0.iter()
                .zip(&b.0)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "hidden state of prompt {i}"
        );
        assert_eq!((&a.1, &a.2), (&b.1, &b.2), "reply or drafts of prompt {i}");
    }
}

/// Two drafted requests that share their first tokens, with a trim when the
/// second one restores the prefix: the first one leaves more than 24,576 rows.
#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn a_restored_prefix_drafts_after_the_trim_as_a_whole_prompt() {
    const TOKENS: usize = 128;
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), size, 14_000).unwrap();
    model.enable_speculation().unwrap();
    let mut head = mtp::MtpHead::load(
        &model,
        env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
    )
    .unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16_384)])
        .unwrap();
    model.set_fp16_prefill(true).unwrap();
    model.set_prefix_snapshots(3).unwrap();
    let first: Vec<u32> = (0..12_000).map(|i| 100_000 + i * 7).collect();
    let mut next = first[..8_192].to_vec();
    next.extend(200_001..200_301);
    let mut run = |prompt: &[u32], resume: usize| {
        assert_eq!(model.begin(prompt, &[8_192]).unwrap(), resume);
        let before = model.bindings.embedding.held_rows().unwrap();
        let id = model.prompt(prompt).unwrap();
        head.follow(&mut model, id).unwrap();
        let (ids, stats) = mtp::generate_mtp(
            &mut model,
            &mut head,
            prompt,
            id,
            TOKENS,
            u32::MAX,
            mtp::CatchUp::Lazy,
        )
        .unwrap();
        (
            before,
            model.bindings.embedding.trims(),
            ids,
            format!("{:?} {:?} {:?}", stats.passes, stats.lookup, stats.head),
        )
    };
    let filled = run(&first, 0);
    let resumed = run(&next, 8_192);
    // The restore trimmed the rows of the first request.
    assert_eq!(
        (filled.1, resumed.0, resumed.1),
        (0, crate::embedding_table::FIRST_ROWS, 1)
    );
    model.start_afresh().unwrap();
    model.set_prefix_snapshots(0).unwrap();
    assert_eq!(model.begin(&next, &[]).unwrap(), 0);
    let id = model.prompt(&next).unwrap();
    head.follow(&mut model, id).unwrap();
    let (ids, stats) = mtp::generate_mtp(
        &mut model,
        &mut head,
        &next,
        id,
        TOKENS,
        u32::MAX,
        mtp::CatchUp::Lazy,
    )
    .unwrap();
    assert_eq!(
        (resumed.2, resumed.3),
        (
            ids,
            format!("{:?} {:?} {:?}", stats.passes, stats.lookup, stats.head)
        )
    );
}
