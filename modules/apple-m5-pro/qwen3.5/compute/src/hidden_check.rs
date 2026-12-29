//! `NativeModel::hidden` against the state `greedy` leaves for the output head.
use super::*;
use std::{fs::File, io::BufReader};

const OUTPUTS: usize = 8;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `hidden` equals the state of a generation prompt bit for bit up to 16 IDs,
/// and within the tolerance approved for embeddings where it takes a faster
/// route.
fn assert_state(values: &[f32], expected: &[f32], n: usize) {
    if n < crate::prefill::MIN_PROMPT {
        assert!(
            bits(values) == bits(expected),
            "hidden state changed at {n}"
        );
        return;
    }
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
    let cosine = dot(values, expected) / (dot(values, values) * dot(expected, expected)).sqrt();
    assert!(cosine >= 0.999, "cosine {cosine} at {n}");
}

fn generate(model: &mut NativeModel, prompt: &[u32]) -> Vec<u32> {
    model.reset().unwrap();
    let mut ids = vec![model.greedy(prompt).unwrap()];
    while ids.len() < OUTPUTS {
        ids.push(model.greedy(&[ids[ids.len() - 1]]).unwrap());
    }
    ids
}

/// The served route with a prediction head: a plain prompt, then drafts.
#[cfg(feature = "mtp")]
fn draft(
    model: &mut NativeModel,
    head: &mut mtp::MtpHead,
    prompt: &[u32],
    count: usize,
) -> Vec<u32> {
    model.reset().unwrap();
    let first = model.greedy(prompt).unwrap();
    let mut ids = vec![first];
    head.follow(model, first).unwrap();
    mtp::stream_mtp(
        model,
        head,
        prompt,
        first,
        count - 1,
        mtp::CatchUp::Lazy,
        |id| {
            ids.push(id);
            Ok(true)
        },
    )
    .unwrap();
    ids
}

/// An embedding between two drafted generations equals the state of a plain
/// prompt and leaves the second generation unchanged. Prompts of 2 to 16 IDs
/// take the exact passes before the head follows them.
#[cfg(feature = "mtp")]
#[test]
#[ignore = "loads OmniCoder with its prediction head and requires exclusive GPU access"]
fn hidden_state_and_drafts_share_a_session_with_a_head() {
    const COUNT: usize = 64;
    let file =
        File::open(std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer =
        crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
            .unwrap();
    let ids = crate::text::encode(
        &tokenizer,
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap()
    .repeat(2);
    let mut model = NativeModel::load(reader, size, 4097 + COUNT).unwrap();
    model.enable_speculation().unwrap();
    let mut head = mtp::MtpHead::load(
        &model,
        std::env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
    )
    .unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16_384)])
        .unwrap();
    model.set_fp16_prefill(true).unwrap();
    // The plugin's automatic choice with a head.
    model.set_matrix_reader(MatrixReader::Off).unwrap();
    for n in [1, 2, 3, 8, 15, 16, 17, 18, 31, 32, 33, 64, 257, 1025, 4097] {
        let prompt = &ids[..n];
        // The reference takes no exact pass and no draft.
        model.short_prompt = 0;
        model.prefill_enabled = n >= crate::prefill::MIN_PROMPT;
        model.reset().unwrap();
        let mut plain = vec![model.greedy(prompt).unwrap()];
        let expected = model.read_normalized().unwrap();
        while plain.len() < COUNT {
            plain.push(model.greedy(&[plain[plain.len() - 1]]).unwrap());
        }
        model.short_prompt = SHORT_PROMPT;
        model.prefill_enabled = true;
        for visit in 0..2 {
            assert_eq!(
                draft(&mut model, &mut head, prompt, COUNT),
                plain,
                "drafts at {n}, visit {visit}"
            );
            model.reset().unwrap();
            assert_state(&model.hidden(prompt).unwrap(), &expected, n);
        }
        println!("HIDDEN_WITH_HEAD n={n} drafts_equal=true");
    }
}

#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn hidden_state_matches_generation_and_leaves_it_unchanged() {
    // Both sides of the blocked, hybrid and wide prompt thresholds.
    let sizes = [1, 16, 17, 32, 33, 100, 256, 257, 1025, 2049, 4097];
    let file =
        File::open(std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer =
        crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
            .unwrap();
    let ids = crate::text::encode(
        &tokenizer,
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap()
    .repeat(2);
    let mut model = NativeModel::load(reader, size, sizes[sizes.len() - 1] + OUTPUTS).unwrap();
    model.set_fp16_prefill(true).unwrap();
    assert!(model.hidden(&[]).is_err());
    assert!(model.hidden(&vec![0; model.capacity() + 1]).is_err());

    let reference = generate(&mut model, &ids[..1025]);
    for n in sizes {
        model.reset().unwrap();
        model.greedy(&ids[..n]).unwrap();
        let expected = model.read_normalized().unwrap();
        let allocated = model.metal_allocated_bytes();
        for visit in 0..2 {
            model.reset().unwrap();
            let values = model.hidden(&ids[..n]).unwrap();
            assert_eq!(values.len(), crate::qwen35::WIDTH as usize);
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0));
            assert_state(&values, &expected, n);
            assert_eq!(model.position(), n);
            assert_eq!(
                model.metal_allocated_bytes(),
                allocated,
                "allocation at {n}, visit {visit}"
            );
        }
        assert_eq!(
            generate(&mut model, &ids[..1025]),
            reference,
            "generation after an embedding of {n}"
        );
        println!("HIDDEN n={n} allocated={allocated}");
    }
}

/// `hidden` advances the session like `greedy`: generation can continue from it.
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn hidden_state_advances_the_sequence_like_greedy() {
    let file =
        File::open(std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), size, 64).unwrap();
    model.set_fp16_prefill(true).unwrap();
    let ids: Vec<u32> = (100..120).collect();
    model.greedy(&ids).unwrap();
    let expected = model.greedy(&[198]).unwrap();
    model.reset().unwrap();
    model.hidden(&ids).unwrap();
    assert_eq!(model.greedy(&[198]).unwrap(), expected);
}
