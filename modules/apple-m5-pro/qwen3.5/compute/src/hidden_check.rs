//! `NativeModel::hidden` against the state `greedy` leaves for the output head.
use super::*;
use std::{fs::File, io::BufReader};

const OUTPUTS: usize = 8;

fn bits(values: &[f32]) -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() }

fn generate(model: &mut NativeModel, prompt: &[u32]) -> Vec<u32> {
    model.reset().unwrap();
    let mut ids = vec![model.greedy(prompt).unwrap()];
    while ids.len() < OUTPUTS { ids.push(model.greedy(&[ids[ids.len() - 1]]).unwrap()); }
    ids
}

#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn hidden_state_matches_generation_and_leaves_it_unchanged() {
    // Both sides of the blocked, hybrid and wide prompt thresholds.
    let sizes = [1, 16, 17, 256, 257, 1025, 2049, 4097];
    let file = File::open(std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer = crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let ids = crate::text::encode(&tokenizer, include_str!("../tests/fixtures/python_decode_3000.py")).unwrap().repeat(2);
    let mut model = NativeModel::load(reader, size, sizes[sizes.len() - 1] + OUTPUTS).unwrap();
    model.set_fp16_prefill(true).unwrap();
    assert!(model.hidden(&[]).is_err());
    assert!(model.hidden(&vec![0; model.capacity() + 1]).is_err());

    let reference = generate(&mut model, &ids[..1025]);
    for n in sizes {
        model.reset().unwrap();
        model.greedy(&ids[..n]).unwrap();
        let expected = bits(&model.read_normalized().unwrap());
        let allocated = model.metal_allocated_bytes();
        for visit in 0..2 {
            model.reset().unwrap();
            let values = model.hidden(&ids[..n]).unwrap();
            assert_eq!(values.len(), crate::qwen35::WIDTH as usize);
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0));
            assert!(bits(&values) == expected, "hidden state changed at {n}, visit {visit}");
            assert_eq!(model.position(), n);
            assert_eq!(model.metal_allocated_bytes(), allocated, "allocation at {n}, visit {visit}");
        }
        assert_eq!(generate(&mut model, &ids[..1025]), reference, "generation after an embedding of {n}");
        println!("HIDDEN n={n} bit-identical=true allocated={allocated}");
    }
}

/// `hidden` advances the session like `greedy`: generation can continue from it.
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn hidden_state_advances_the_sequence_like_greedy() {
    let file = File::open(std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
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
