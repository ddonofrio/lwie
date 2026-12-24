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
        (Layout::File, _) => index * (header + 128) + at,
        (Layout::Planes, None) => codes + index * header + at,
        (Layout::Planes, Some(code)) => index * 128 + code,
        (Layout::Columns, None) => codes + ((row / 32 * blocks + block) * 32 + row % 32) * header + at,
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
    for layout in Layout::ALL {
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
fn another_size_is_refused() {
    assert!(arrange(Layout::Planes, &[0; 8]).is_err());
}
