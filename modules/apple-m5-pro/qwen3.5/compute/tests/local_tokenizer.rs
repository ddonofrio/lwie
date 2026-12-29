use lwie::{bpe::ByteBpe, gguf};
use std::{env, fs::File, io::BufReader};

#[test]
#[ignore = "requires LWIE_TEST_GGUF pointing to the exact OmniCoder Q8_0 artifact; metadata only"]
fn local_omnicoder_hello_matches_the_audited_ids() {
    let path = env::var_os("LWIE_TEST_GGUF").expect("set LWIE_TEST_GGUF explicitly");
    let file = File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    assert_eq!(len, 9_527_501_120);
    let mut reader = BufReader::new(file);
    assert_eq!(gguf::inspect(&mut reader, len).unwrap().tensors.len(), 427);
    let tokenizer = ByteBpe::from_gguf(gguf::read_tokenizer(&mut reader, len).unwrap()).unwrap();
    assert_eq!(tokenizer.eos(), 248046);
    for (word, id) in [("hello", 14556), ("Hello", 9419)] {
        assert_eq!(tokenizer.encode_piece(word).unwrap(), [id]);
        assert_eq!(tokenizer.decode_bytes(id).unwrap(), word.as_bytes());
    }
    let ids =
        lwie::text::encode(&tokenizer, include_str!("fixtures/python_decode_3000.py")).unwrap();
    assert_eq!(ids.len(), 3000);
    let fingerprint = ids
        .iter()
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf29ce484222325u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
    assert_eq!(fingerprint, 0x2e153d6828889106);
}
