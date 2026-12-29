use lwie_qwen4_metal::token_rows::{Rows, HELD, ROW};
use std::fs::{self, File};

const START: usize = 100;

fn row(token: u32) -> Vec<u8> {
    (0..ROW)
        .map(|byte| {
            (token
                .wrapping_mul(2_654_435_761)
                .wrapping_add(byte as u32 * 97)
                >> 13) as u8
        })
        .collect()
}

fn rows(name: &str, count: usize) -> Rows<ROW> {
    let path = std::env::temp_dir().join(format!("lwie-token-rows-{name}-{}", std::process::id()));
    let mut bytes = vec![7; START];
    (0..count as u32).for_each(|token| bytes.extend(row(token)));
    fs::write(&path, &bytes).unwrap();
    let file = File::open(&path).unwrap();
    fs::remove_file(&path).unwrap();
    Rows::of(file, START as u64, count, HELD).unwrap()
}

#[test]
fn every_token_gets_its_own_row() {
    let count = HELD + 5000;
    let mut rows = rows("own", count);
    rows.warm().unwrap();
    let mut token = 1_u32;
    // More tokens than places, so rows leave and come back.
    for pass in 0..40 {
        let tokens: Vec<u32> = (0..[1, 8, 2048][pass % 3])
            .map(|_| {
                token = token.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (token >> 8) % count as u32
            })
            .collect();
        let mut output = vec![0; tokens.len() * ROW];
        rows.copy(&tokens, &mut output).unwrap();
        for (token, found) in tokens.iter().zip(output.as_chunks::<ROW>().0) {
            assert!(found[..] == row(*token), "token {token} of pass {pass}");
        }
    }
    assert!(rows.read_count() > 0);
}

#[test]
fn a_row_is_read_once_while_it_stays() {
    let count = HELD + 100;
    let mut rows = rows("once", count);
    let mut output = vec![0; 3 * ROW];
    let far = HELD as u32 + 3;
    rows.copy(&[0, far, far], &mut output).unwrap();
    rows.copy(&[far, 5, far], &mut output).unwrap();
    assert_eq!(rows.read_count(), 1);
    assert!(rows.copy(&[count as u32], &mut output[..ROW]).is_err());
}

#[test]
fn a_small_matrix_stays_whole() {
    let mut rows = rows("small", 300);
    let mut output = vec![0; ROW];
    rows.copy(&[299], &mut output).unwrap();
    assert!(output == row(299) && rows.read_count() == 0);
}
