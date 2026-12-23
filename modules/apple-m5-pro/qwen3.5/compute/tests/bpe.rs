use lwie::{bpe::ByteBpe, gguf::TokenizerData};

fn tokenizer(merges: &[&str]) -> ByteBpe {
    let tokens = ["a", "b", "c", "ab", "bc", "abc", "Ġ", "Ã", "©", "[EOS]"];
    let mut types = vec![1; tokens.len()];
    types[9] = 3;
    ByteBpe::from_gguf(TokenizerData {
        tokens: tokens.iter().map(|s| s.to_string()).collect(),
        token_types: types,
        merges: merges.iter().map(|s| s.to_string()).collect(),
        eos: 9,
    })
    .unwrap()
}

#[test]
fn the_lowest_merge_rank_wins_even_when_the_pair_is_later() {
    assert_eq!(
        tokenizer(&["b c", "a b"]).encode_piece("abc").unwrap(),
        [0, 4]
    );
}

#[test]
fn new_pairs_are_considered_after_a_merge() {
    assert_eq!(
        tokenizer(&["a b", "ab c"]).encode_piece("abc").unwrap(),
        [5]
    );
}

#[test]
fn nonascii_bytes_round_trip_across_token_boundaries() {
    let bpe = tokenizer(&[]);
    let encoded = bpe.encode_piece(" é").unwrap();
    assert_eq!(encoded, [6, 7, 8]);
    let bytes: Vec<u8> = encoded
        .into_iter()
        .flat_map(|id| bpe.decode_bytes(id).unwrap())
        .collect();
    assert_eq!(bytes, " é".as_bytes());
}

#[test]
fn bad_control_out_of_range_and_missing_symbols_are_rejected() {
    let bpe = tokenizer(&[]);
    assert_eq!(bpe.eos(), 9);
    assert!(bpe.decode_bytes(bpe.eos()).is_err());
    assert!(bpe.decode_bytes(900).is_err());
    assert!(bpe.encode_piece("x").is_err());
    assert!(bpe.encode_piece(&"a".repeat(4097)).is_err());
    assert!(bpe.encode_piece("").unwrap().is_empty());
}

#[test]
fn queued_merges_match_reference_across_overlapping_rules() {
    let rules = [
        "a a", "b b", "a b", "b a", "aa a", "a aa", "ab a", "a ba", "bb b", "b bb", "ab b", "b ab",
        "aa bb", "ab ab", "ba ba", "a a", "aa a", "b ab",
    ];
    let tokens = [
        "a", "b", "aa", "bb", "ab", "ba", "aaa", "aba", "bbb", "abb", "bab", "aabb", "abab",
        "baba", "<end>",
    ];
    for n in 0..rules.len() {
        let data = || TokenizerData {
            tokens: tokens.iter().map(|v| v.to_string()).collect(),
            token_types: (0..tokens.len())
                .map(|i| if i + 1 == tokens.len() { 3 } else { 1 })
                .collect(),
            merges: rules
                .iter()
                .cycle()
                .skip(n)
                .take(rules.len())
                .map(|v| v.to_string())
                .collect(),
            eos: (tokens.len() - 1) as u32,
        };
        let queue = ByteBpe::from_gguf(data()).unwrap();
        let ordered = data().merges;
        let old = |text: &str| {
            let mut pieces: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
            while let Some((_, index)) = pieces
                .windows(2)
                .enumerate()
                .filter_map(|(i, group)| {
                    let key = format!("{} {}", group[0], group[1]);
                    ordered.iter().position(|v| v == &key).map(|rank| (rank, i))
                })
                .min()
            {
                let right = pieces.remove(index + 1);
                pieces[index].push_str(&right);
            }
            pieces
                .iter()
                .map(|v| tokens.iter().position(|t| t == v).unwrap() as u32)
                .collect::<Vec<_>>()
        };
        for len in 0..=8 {
            for bits in 0..1 << len {
                let text: String = (0..len)
                    .map(|pos| if bits & (1 << pos) == 0 { 'a' } else { 'b' })
                    .collect();
                assert_eq!(queue.encode_piece(&text).unwrap(), old(&text), "{n} {text}");
            }
        }
    }
}
