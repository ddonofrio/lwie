use lwie::gguf::{inspect, TensorType};
use std::io::Cursor;

fn u32(out: &mut Vec<u8>, n: u32) {
    out.extend(n.to_le_bytes());
}

fn u64(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}

fn string(out: &mut Vec<u8>, text: &str) {
    u64(out, text.len() as u64);
    out.extend(text.as_bytes());
}

fn fixture(kind: u32, offset: u64, width: u64) -> (Vec<u8>, u64) {
    let mut out = b"GGUF".to_vec();
    u32(&mut out, 3);
    u64(&mut out, 1);
    u64(&mut out, 2);
    string(&mut out, "general.architecture");
    u32(&mut out, 8);
    string(&mut out, "qwen35");
    string(&mut out, "general.file_type");
    u32(&mut out, 4);
    u32(&mut out, 7);
    string(&mut out, "output.weight");
    u32(&mut out, 1);
    u64(&mut out, width);
    u32(&mut out, kind);
    u64(&mut out, offset);
    let start = ((out.len() as u64) + 31) & !31;
    (out, start)
}

#[test]
fn a_quantized_directory_is_read_without_weight_bytes() {
    let (header, start) = fixture(8, 0, 32);
    let mut reader = Cursor::new(header);
    let directory = inspect(&mut reader, start + 34).unwrap();
    assert!(reader.position() <= start);
    assert_eq!(directory.data_offset, start);
    assert_eq!(directory.tensors[0].kind, TensorType::Q8_0);
    assert_eq!(directory.tensors[0].bytes, 34);
}

/// Each limit refuses for its own reason.
fn refused(header: Vec<u8>, length: u64, reason: &str) {
    let error = inspect(Cursor::new(header), length).unwrap_err().to_string();
    assert!(error.contains(reason), "{error}");
}

#[test]
fn a_tensor_past_the_file_is_refused() {
    let (header, start) = fixture(8, 0, 32);
    refused(header, start + 33, "extends past the file");
}

#[test]
fn an_unsupported_tensor_type_is_refused() {
    let (header, start) = fixture(2, 0, 32);
    refused(header, start + 128, "only F32 and Q8_0");
}

#[test]
fn a_partial_quantization_block_is_refused() {
    let (header, start) = fixture(8, 0, 31);
    refused(header, start + 128, "tensor dimensions");
}

#[test]
fn a_misaligned_tensor_is_refused() {
    let (header, start) = fixture(8, 1, 32);
    refused(header, start + 128, "Misaligned");
}

fn tokenizer_fixture(eos: u32) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    u32(&mut out, 3);
    u64(&mut out, 0);
    u64(&mut out, 6);
    for (key, value) in [("model", "gpt2"), ("pre", "qwen35")] {
        string(&mut out, &format!("tokenizer.ggml.{key}"));
        u32(&mut out, 8);
        string(&mut out, value);
    }
    for (key, values) in [("tokens", &["h", "i", "hi"][..]), ("merges", &["h i"][..])] {
        string(&mut out, &format!("tokenizer.ggml.{key}"));
        u32(&mut out, 9);
        u32(&mut out, 8);
        u64(&mut out, values.len() as u64);
        for text in values {
            string(&mut out, text);
        }
    }
    string(&mut out, "tokenizer.ggml.token_type");
    u32(&mut out, 9);
    u32(&mut out, 5);
    u64(&mut out, 3);
    for ty in [1, 1, 3] {
        u32(&mut out, ty);
    }
    string(&mut out, "tokenizer.ggml.eos_token_id");
    u32(&mut out, 4);
    u32(&mut out, eos);
    out
}

#[test]
fn embedded_tokenizer_tables_are_read_without_weights() {
    let buf = tokenizer_fixture(2);
    let len = buf.len() as u64;
    let data = lwie::gguf::read_tokenizer(Cursor::new(buf), len).unwrap();
    assert_eq!(data.tokens, ["h", "i", "hi"]);
    assert_eq!(data.token_types, [1, 1, 3]);
    assert_eq!(data.merges, ["h i"]);
    assert_eq!(data.eos, 2);
}

#[test]
fn a_tokenizer_eos_outside_the_vocabulary_is_refused() {
    let buf = tokenizer_fixture(3);
    let len = buf.len() as u64;
    assert!(lwie::gguf::read_tokenizer(Cursor::new(buf), len).is_err());
}
