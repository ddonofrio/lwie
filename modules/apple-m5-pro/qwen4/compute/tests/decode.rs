//! Compares the scalar decoders with fixtures from llama.cpp's reference decoders.
//! `fixtures/decode/generate.c` writes the files and states the pinned revision.

use lwie_qwen4_metal::decode::Format;
use std::io::ErrorKind;

// FNV-1a digests of all 65,536 decoded patterns, printed by the generator.
const F16_DIGEST: u64 = 0x5d79_f1b0_86f3_0345;
const BF16_DIGEST: u64 = 0x43a1_3836_c4ca_3b25;

struct Fixture {
    format: Format,
    blocks: &'static [u8],
    values: &'static [u8],
}

macro_rules! fixture {
    ($format:ident, $name:literal) => {
        Fixture {
            format: Format::$format,
            blocks: include_bytes!(concat!("fixtures/decode/", $name, ".blocks.bin")),
            values: include_bytes!(concat!("fixtures/decode/", $name, ".values.bin")),
        }
    };
}

const FIXTURES: [Fixture; 9] = [
    fixture!(F32, "f32"),
    fixture!(F16, "f16"),
    fixture!(BF16, "bf16"),
    fixture!(Q8_0, "q8_0"),
    fixture!(Q4_K, "q4_k"),
    fixture!(Q5_K, "q5_k"),
    fixture!(Q6_K, "q6_k"),
    fixture!(IQ4_XS, "iq4_xs"),
    fixture!(IQ4_NL, "iq4_nl"),
];

impl Fixture {
    fn expected(&self) -> Vec<u32> {
        self.values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn digest(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        })
}

#[test]
fn every_format_matches_the_reference_bit_for_bit() {
    for fixture in &FIXTURES {
        let expected = fixture.expected();
        let blocks = fixture.blocks.len() / fixture.format.block_bytes();
        assert!(blocks >= 15, "{:?}", fixture.format);
        assert_eq!(
            expected.len(),
            blocks * fixture.format.block_values(),
            "{:?}",
            fixture.format
        );
        let mut output = vec![0.0; expected.len()];
        fixture.format.decode(fixture.blocks, &mut output).unwrap();
        for (i, (got, want)) in bits(&output).into_iter().zip(expected).enumerate() {
            assert_eq!(
                got, want,
                "{:?} value {i}: {got:08x} against {want:08x}",
                fixture.format
            );
        }
    }
}

#[test]
fn every_16_bit_pattern_matches_the_reference_digest() {
    let packed: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let mut output = vec![0.0; 65_536];
    for (format, want) in [(Format::F16, F16_DIGEST), (Format::BF16, BF16_DIGEST)] {
        format.decode(&packed, &mut output).unwrap();
        assert_eq!(digest(&output), want, "{format:?}");
    }
}

#[test]
fn a_range_can_start_and_end_inside_a_block() {
    for fixture in &FIXTURES {
        let expected = fixture.expected();
        let width = fixture.format.block_values();
        for first in [
            0,
            1,
            width / 2,
            width - 1,
            width,
            width + 1,
            2 * width + width / 3,
        ] {
            for count in [0, 1, width - 1, width, width + 1, 3 * width + 5] {
                let mut output = vec![0.0; count];
                fixture
                    .format
                    .decode_from(fixture.blocks, first, &mut output)
                    .unwrap();
                assert_eq!(
                    bits(&output),
                    expected[first..first + count],
                    "{:?} from {first}, {count} values",
                    fixture.format
                );
            }
        }
    }
}

#[test]
fn an_expert_is_one_contiguous_byte_range() {
    // Rows of expert e in a width × rows × 256 tensor start at row e * rows.
    for (format, width, rows, bytes) in [
        (Format::IQ4_XS, 2048, 512, 557_056), // gate and up
        (Format::Q4_K, 512, 2048, 589_824),   // down
    ] {
        for expert in 0..256 {
            assert_eq!(
                format
                    .row_bytes(width, expert * rows..(expert + 1) * rows)
                    .unwrap(),
                expert * bytes..(expert + 1) * bytes
            );
        }
    }
    assert_eq!(
        Format::IQ4_XS.row_bytes(2048, 0..512 * 256).unwrap(),
        0..142_606_336
    );
}

#[test]
fn an_expert_decodes_from_its_offset_alone() {
    // Three experts of 2 rows of 512 values, stacked from twelve reference blocks.
    for fixture in &FIXTURES {
        let format = fixture.format;
        if format.block_values() != 256 {
            continue;
        }
        let tensor = &fixture.blocks[3 * format.block_bytes()..15 * format.block_bytes()];
        let expected = &fixture.expected()[3 * 256..15 * 256];
        for expert in 0..3 {
            let range = format.row_bytes(512, expert * 2..(expert + 1) * 2).unwrap();
            let mut output = vec![0.0; 1024];
            format
                .decode(
                    &tensor[range.start as usize..range.end as usize],
                    &mut output,
                )
                .unwrap();
            let first = expert as usize * 1024;
            assert_eq!(
                bits(&output),
                expected[first..first + 1024],
                "{format:?} expert {expert}"
            );
        }
    }
}

#[test]
fn an_n_gram_row_is_72_bytes() {
    let row = |index| Format::IQ4_NL.row_bytes(128, index..index + 1).unwrap();
    assert_eq!(row(0), 0..72);
    assert_eq!(row(160_003_583), 11_520_257_976..11_520_258_048);
    // Splash's documentation gives 90 bytes for a row of 160 values.
    assert_eq!(Format::IQ4_NL.row_bytes(160, 0..1).unwrap(), 0..90);

    let fixture = &FIXTURES[8];
    let range = row(2);
    let mut output = [0.0; 128];
    fixture
        .format
        .decode(
            &fixture.blocks[range.start as usize..range.end as usize],
            &mut output,
        )
        .unwrap();
    assert_eq!(bits(&output), fixture.expected()[256..384]);
}

#[test]
fn invalid_shapes_and_scales_are_errors() {
    let kind = |result: std::io::Result<()>| result.unwrap_err().kind();
    let mut output = [0.0; 32];
    assert_eq!(
        kind(Format::Q8_0.decode(&[0; 33], &mut output)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(Format::Q8_0.decode(&[0; 35], &mut output)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(Format::Q8_0.decode(&[0; 68], &mut output)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(Format::Q8_0.decode_from(&[0; 34], 1, &mut output)),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(Format::Q8_0.decode_from(&[0; 34], usize::MAX, &mut output)),
        ErrorKind::InvalidInput
    );
    let ranges = [(0, 0..1), (255, 0..1), (256, 0..u64::MAX)];
    for (width, rows) in ranges {
        assert_eq!(
            Format::Q4_K.row_bytes(width, rows).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        Format::F32.row_bytes(u64::MAX, 0..1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let reversed = std::ops::Range { start: 2, end: 1 };
    assert_eq!(
        Format::Q4_K.row_bytes(256, reversed).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // The offsets of every F16 scale and minimum.
    for (format, at) in [
        (Format::Q8_0, 0),
        (Format::IQ4_NL, 0),
        (Format::IQ4_XS, 0),
        (Format::Q4_K, 0),
        (Format::Q4_K, 2),
        (Format::Q5_K, 0),
        (Format::Q5_K, 2),
        (Format::Q6_K, 208),
    ] {
        for half in [0x7c00u16, 0xfc00, 0x7e00] {
            let mut block = vec![0; format.block_bytes()];
            block[at..at + 2].copy_from_slice(&half.to_le_bytes());
            let mut output = vec![0.0; format.block_values()];
            assert_eq!(
                kind(format.decode(&block, &mut output)),
                ErrorKind::InvalidData,
                "{format:?}"
            );
        }
    }
}
