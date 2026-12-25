use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::expert::{arrange, Layout, BYTES, MATRICES};

/// Bytes that repeat only after a length that shares no factor with a block.
fn expert() -> Vec<u8> {
    let mut state = 1u32;
    (0..BYTES).map(|_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    }).collect()
}

/// Where a layout keeps byte `at` of a block, by the addresses the kernel uses.
fn address(layout: Layout, rows: usize, blocks: usize, header: usize, row: usize, block: usize, at: usize) -> usize {
    let index = row * blocks + block;
    let codes = rows * blocks * 128;
    match (layout, at.checked_sub(header)) {
        (Layout::Tiles, _) | (Layout::Wide | Layout::Broad, _) | (Layout::Nibbles, Some(_)) => unreachable!("codes change their bytes"),
        (Layout::Nibbles, None) => row / 32 * 9216 + 8192 + (block * 32 + row % 32) * header + at,
        (Layout::Columns, None) =>
            codes + ((row / 32 * blocks + block) * 32 + row % 32) * header + at,
        (Layout::File, _) => index * (header + 128) + at,
        (Layout::Planes, None) => codes + index * header + at,
        (Layout::Planes, Some(code)) => index * 128 + code,
        (Layout::Columns, Some(code)) =>
            ((row / 32 * blocks + block) * 4 + code / 32) * 1024 + row % 32 * 32 + code % 32,
    }
}

#[test]
fn an_expert_has_the_size_of_the_file() {
    assert_eq!(BYTES, 1_703_936);
}

#[test]
fn every_layout_holds_each_byte_at_its_address() {
    let expert = expert();
    for layout in [Layout::File, Layout::Planes, Layout::Columns] {
        let arranged = arrange(layout, &expert).unwrap();
        assert_eq!(arranged.len(), BYTES);
        let mut base = 0;
        for matrix in MATRICES {
            let (blocks, bytes) = (matrix.inputs / 256, matrix.format.block_bytes());
            for row in 0..matrix.rows {
                for block in 0..blocks {
                    for at in 0..bytes {
                        let stored = expert[base + (row * blocks + block) * bytes + at];
                        let moved = base + address(layout, matrix.rows, blocks, bytes - 128, row, block, at);
                        assert_eq!(arranged[moved], stored, "{layout:?} row {row} block {block} byte {at}");
                    }
                }
            }
            base += matrix.bytes();
        }
    }
}

#[test]
fn nibbles_keep_a_group_of_down_together() {
    let expert = expert();
    let arranged = arrange(Layout::Nibbles, &expert).unwrap();
    let [gate, up, down] = MATRICES;
    let base = gate.bytes() + up.bytes();
    assert_eq!(arranged[..base], expert[..base]);
    assert_eq!(down.format, Format::Q4_K);
    let (stored, moved) = (&expert[base..], &arranged[base..]);
    for row in 0..2048 {
        for block in 0..2 {
            for at in 0..16 {
                assert_eq!(moved[address(Layout::Nibbles, 2048, 2, 16, row, block, at)], stored[(row * 2 + block) * 144 + at]);
            }
            for input in 0..256 {
                let (group, l) = (input / 32, input % 32);
                let want = stored[(row * 2 + block) * 144 + 16 + group / 2 * 32 + l] >> (4 * (group % 2)) & 15;
                let start = row / 32 * 9216 + ((block * 8 + group) * 32 + row % 32) * 16;
                assert_eq!(moved[start + l / 2] >> (4 * (l % 2)) & 15, want, "row {row} block {block} input {input}");
            }
        }
    }
}

#[test]
fn tiles_join_columns_and_nibbles() {
    let expert = expert();
    let [columns, nibbles, tiles] = [Layout::Columns, Layout::Nibbles, Layout::Tiles].map(|layout| arrange(layout, &expert).unwrap());
    let down = MATRICES[0].bytes() + MATRICES[1].bytes();
    assert_eq!(tiles[..down], columns[..down]);
    assert_eq!(tiles[down..], nibbles[down..]);
}

#[test]
fn wide_puts_64_rows_side_by_side() {
    let expert = expert();
    let [tiles, wide, broad] = [Layout::Tiles, Layout::Wide, Layout::Broad].map(|layout| arrange(layout, &expert).unwrap());
    let (matrix, codes) = (MATRICES[0].bytes(), 512 * 1024);
    assert_eq!(wide[2 * matrix..], tiles[2 * matrix..]);
    assert_eq!(broad[2 * matrix..], tiles[2 * matrix..]);
    for base in [0, matrix] {
        for row in 0..512 {
            let stored = &expert[base + row * 1088..][..1088];
            for group in 0..64 {
                let place = ((row / 64 * 64 + group) * 64 + row % 64) * 16;
                assert_eq!(wide[base + place..][..16], stored[group / 8 * 136 + 8 + group % 8 * 16..][..16], "row {row} group {group}");
            }
            for run in 0..32 {
                let place = ((row / 64 * 32 + run) * 64 + row % 64) * 32;
                assert_eq!(broad[base + place..][..32], stored[run / 4 * 136 + 8 + run % 4 * 32..][..32], "row {row} run {run}");
            }
            for block in 0..8 {
                let place = codes + ((row / 64 * 8 + block) * 64 + row % 64) * 8;
                assert_eq!(wide[base + place..][..8], stored[block * 136..][..8], "row {row} block {block}");
                assert_eq!(broad[base + place..][..8], stored[block * 136..][..8], "row {row} block {block}");
            }
        }
    }
}

#[test]
fn another_size_is_refused() {
    assert!(arrange(Layout::Planes, &[0; 8]).is_err());
}
