//! Q8_0 projections of several positions in the matrix units of the M5.
//!
//! `spec_q8` keeps the bits of the single-position kernel and reads the
//! weights once for every four positions. These kernels read them once for up
//! to 32, but round positions to BF16 or FP16 and weights to FP16 inside the
//! units. A joint pass over several sequences can use them; a pass that
//! promises the bits of plain steps can't. See `spec_matrix.metal`.
use crate::metal::{SpecLayout, SpecWidth};

/// How the units get the positions (the source's HOLD).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Hold {
    /// Lanes round FP32 values to BF16.
    Bf16,
    /// Lanes round FP32 values to FP16: eight times finer, and a value
    /// past 65,504 becomes 65,504.
    Fp16,
    /// The units read BF16 values that `ROUND_ENTRY` stored.
    #[cfg(test)]
    Stored,
    /// The units read FP16 values that `ROUND_HALF_ENTRY` stored, with the same cut.
    StoredFp16,
    /// SIMD-group matrices of 8 by 8 take FP32 values, in place of the units.
    #[cfg(test)]
    Simd,
}

/// Outputs of a threadgroup, and of a SIMD group's product.
pub(crate) const OUTPUTS: u32 = 32;
const THREADGROUP_BYTES: u32 = 32 << 10;

/// The work of one threadgroup: `lanes` position groups of `positions` each.
/// In a position group `parts` SIMD groups split the inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    pub positions: u32,
    pub hold: Hold,
    pub parts: u32,
    pub lanes: u32,
}

impl Shape {
    pub(crate) const fn new(positions: u32, hold: Hold, parts: u32, lanes: u32) -> Self {
        Self {
            positions,
            hold,
            parts,
            lanes,
        }
    }

    pub(crate) const fn threads(self) -> u32 {
        self.parts * self.lanes * 32
    }

    /// Positions of a dispatch.
    pub(crate) const fn total(self) -> u32 {
        self.positions * self.lanes
    }

    /// Whether the kernel exists and its sums fit a threadgroup's memory.
    pub(crate) const fn fits(self, layout: SpecLayout) -> bool {
        let planes = if matches!(layout, SpecLayout::GateUp) {
            2
        } else {
            1
        };
        // SIMD-group matrices hold eight positions, and the weights beside the sums.
        #[cfg(test)]
        let beside = if matches!(self.hold, Hold::Simd) {
            self.parts * self.lanes * OUTPUTS * 32 * 2
        } else {
            0
        };
        #[cfg(not(test))]
        let beside = 0;
        matches!(self.positions, 2 | 4 | 8 | 16)
            && (beside == 0 || self.positions >= 8)
            && self.lanes >= 1
            && self.parts.is_power_of_two()
            && self.parts <= 32
            && self.threads() <= 1024
            && self.parts * self.total() * planes * OUTPUTS * 4 + beside <= THREADGROUP_BYTES
    }

    /// Threadgroups for `rows` outputs, if they are whole tiles.
    pub(crate) const fn groups(self, rows: u32) -> Option<u32> {
        if rows > 0 && rows.is_multiple_of(OUTPUTS) {
            Some(rows / OUTPUTS)
        } else {
            None
        }
    }
}

/// One kernel of the library, to append to the source.
pub(crate) fn instance(name: &str, layout: SpecLayout, shape: Shape) -> String {
    let layout = match layout {
        SpecLayout::RowBlocks => "ROWS",
        SpecLayout::GateUp => "GATE_UP",
        SpecLayout::DownTile => "DOWN",
        SpecLayout::Vocab => "VOCAB",
    };
    let Shape {
        positions,
        hold,
        parts,
        lanes,
    } = shape;
    let form = match hold {
        Hold::Bf16 => "float, HELD, 2",
        Hold::Fp16 => "float, HELD, 3",
        #[cfg(test)]
        Hold::Stored => "ushort, STORED, 4",
        Hold::StoredFp16 => "ushort, STORED, 7",
        #[cfg(test)]
        Hold::Simd => "float, SIMD, 6",
    };
    format!("LWIE_MATRIX_{layout}_KERNEL({name}, {positions}, {parts}, {lanes}, {form})\n")
}

pub(crate) const SOURCE: &str = include_str!("spec_matrix.metal");
/// Checks that the units keep the operands where the kernels put them.
pub(crate) const PROBE_ENTRY: &str = "lwie_matrix_probe";
/// The same for positions in memory, in one group of `PROBE_STORED_THREADS`.
pub(crate) const PROBE_STORED_ENTRY: &str = "lwie_matrix_probe_stored";
pub(crate) const PROBE_STORED_THREADS: u32 = 160;
/// Writes the FP16 values that `Hold::StoredFp16` reads.
pub(crate) const ROUND_HALF_ENTRY: &str = "lwie_matrix_round_half";
/// Writes the BF16 values that `Hold::Stored` reads.
#[cfg(test)]
pub(crate) const ROUND_ENTRY: &str = "lwie_matrix_round";

/// Keeps the largest absolute value at the input of each layout's products, as
/// the bits of an FP32, so that a NaN is larger than every number.
#[cfg(test)]
pub(crate) const PEAK_ENTRY: &str = "lwie_matrix_peak";
#[cfg(test)]
pub(crate) const PEAK_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params { uint columns; uint positions; uint stride; uint slot; };
kernel void lwie_matrix_peak(device const float *x [[buffer(0)]], device atomic_uint *peaks [[buffer(1)]],
    constant Params &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint position = i / p.columns;
    if (position >= p.positions) return;
    const uint bits = as_type<uint>(x[position * p.stride + i % p.columns]) & 0x7FFFFFFFu;
    atomic_fetch_max_explicit(&peaks[p.slot], bits, memory_order_relaxed);
}
"#;

/// The kernels of a joint pass eight columns wide, by layout, with their shapes.
/// FP16 takes the time of BF16 and rounds eight times finer. Sixteen parts were
/// ahead in the wide matrices and not in the row blocks (SPEC-03).
pub(crate) const EIGHT: [(&str, Shape); 4] = {
    const fn shape(parts: u32) -> Shape {
        Shape::new(8, Hold::Fp16, parts, 1)
    }
    [
        ("lwie_matrix_rows_8", shape(8)),
        ("lwie_matrix_gate_up_8", shape(16)),
        ("lwie_matrix_down_8", shape(16)),
        ("lwie_matrix_vocab_8", shape(16)),
    ]
};

/// The kernels of a joint pass sixteen columns wide.
pub(crate) const SIXTEEN: [(&str, Shape); 4] = {
    const SHAPE: Shape = Shape::new(16, Hold::Fp16, 8, 1);
    [
        ("lwie_matrix_rows_16", SHAPE),
        ("lwie_matrix_gate_up_16", SHAPE),
        ("lwie_matrix_down_16", SHAPE),
        ("lwie_matrix_vocab_16", SHAPE),
    ]
};

/// The kernels of a joint pass thirty-two columns wide: two groups of sixteen
/// share a threadgroup, and so its read of the weights. Eight parts fill its
/// memory, and gate and up, with twice the sums, have four.
pub(crate) const THIRTY_TWO: [(&str, Shape); 4] = {
    const fn shape(parts: u32) -> Shape {
        Shape::new(16, Hold::Fp16, parts, 2)
    }
    [
        ("lwie_matrix_rows_32", shape(8)),
        ("lwie_matrix_gate_up_32", shape(4)),
        ("lwie_matrix_down_32", shape(8)),
        ("lwie_matrix_vocab_32", shape(8)),
    ]
};

/// The same three tables over positions that a rounding dispatch stored in FP16.
/// The trunk runs these (SPEC-05). The head's few products keep the others, which
/// need no dispatch before them.
const fn stored(
    table: [(&'static str, Shape); 4],
    names: [&'static str; 4],
    parts: [u32; 4],
) -> [(&'static str, Shape); 4] {
    let mut out = table;
    let mut i = 0;
    while i < 4 {
        out[i] = (
            names[i],
            Shape {
                hold: Hold::StoredFp16,
                parts: parts[i],
                ..table[i].1
            },
        );
        i += 1;
    }
    out
}
pub(crate) const STORED: [[(&str, Shape); 4]; 3] = [
    stored(
        EIGHT,
        [
            "lwie_stored_rows_8",
            "lwie_stored_gate_up_8",
            "lwie_stored_down_8",
            "lwie_stored_vocab_8",
        ],
        [16; 4],
    ),
    stored(
        SIXTEEN,
        [
            "lwie_stored_rows_16",
            "lwie_stored_gate_up_16",
            "lwie_stored_down_16",
            "lwie_stored_vocab_16",
        ],
        [8; 4],
    ),
    stored(
        THIRTY_TWO,
        [
            "lwie_stored_rows_32",
            "lwie_stored_gate_up_32",
            "lwie_stored_down_32",
            "lwie_stored_vocab_32",
        ],
        [8, 4, 8, 8],
    ),
];

/// The tables of the library, narrowest first. `table` finds a width's.
pub(crate) const TABLES: [&[(&str, Shape); 4]; 3] = [&EIGHT, &SIXTEEN, &THIRTY_TWO];

/// The place of `width` in `TABLES`.
pub(crate) const fn table(width: SpecWidth) -> Option<usize> {
    match width {
        SpecWidth::Two | SpecWidth::Four | SpecWidth::Five | SpecWidth::Six => None,
        SpecWidth::Eight => Some(0),
        SpecWidth::Sixteen => Some(1),
        SpecWidth::ThirtyTwo => Some(2),
    }
}

/// The kernels of a pass `width` columns wide, by layout. Narrower passes have
/// none: there the exact products read the weights once too.
pub(crate) const fn kernels(width: SpecWidth) -> Option<&'static [(&'static str, Shape); 4]> {
    match table(width) {
        Some(i) => Some(TABLES[i]),
        None => None,
    }
}

/// The source of the engine's library.
pub(crate) fn library() -> String {
    library_with(None)
}

/// The same with the positions of every kernel in the form `hold`.
pub(crate) fn library_with(hold: Option<Hold>) -> String {
    let mut source = String::from(SOURCE);
    for kernels in TABLES.into_iter().chain(&STORED) {
        for (layout, &(name, shape)) in SpecLayout::ALL.into_iter().zip(kernels) {
            // SIMD-group matrices need more memory, so some wide shapes keep their form.
            let other = Shape {
                hold: if matches!(shape.hold, Hold::StoredFp16) {
                    shape.hold
                } else {
                    hold.unwrap_or(shape.hold)
                },
                ..shape
            };
            source.push_str(&instance(
                name,
                layout,
                if other.fits(layout) { other } else { shape },
            ));
        }
    }
    source
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_library_holds_one_fitting_kernel_for_each_layout() {
        let source = library();
        for width in [SpecWidth::Eight, SpecWidth::Sixteen, SpecWidth::ThirtyTwo] {
            for (layout, &(name, shape)) in SpecLayout::ALL.into_iter().zip(kernels(width).unwrap())
            {
                assert_eq!(source.matches(&format!("({name}, ")).count(), 1, "{name}");
                assert!(
                    shape.fits(layout) && shape.total() as usize == width.positions(),
                    "{name}"
                );
                let (name, stored) = STORED[table(width).unwrap()][layout.index()];
                assert_eq!(source.matches(&format!("({name}, ")).count(), 1, "{name}");
                assert!(
                    stored.fits(layout)
                        && stored.total() == shape.total()
                        && stored.hold == Hold::StoredFp16,
                    "{name}"
                );
            }
        }
        assert!(source.contains(&format!("kernel void {PROBE_ENTRY}(")));
        for entry in [ROUND_ENTRY, ROUND_HALF_ENTRY, PROBE_STORED_ENTRY] {
            assert!(source.contains(&format!("kernel void {entry}(")));
        }
    }

    #[test]
    fn an_instance_names_its_positions_parts_and_form() {
        let line = |hold| instance("k", SpecLayout::DownTile, Shape::new(16, hold, 4, 2));
        assert_eq!(
            line(Hold::Bf16),
            "LWIE_MATRIX_DOWN_KERNEL(k, 16, 4, 2, float, HELD, 2)\n"
        );
        assert_eq!(
            line(Hold::Fp16),
            "LWIE_MATRIX_DOWN_KERNEL(k, 16, 4, 2, float, HELD, 3)\n"
        );
        assert_eq!(
            line(Hold::Stored),
            "LWIE_MATRIX_DOWN_KERNEL(k, 16, 4, 2, ushort, STORED, 4)\n"
        );
    }

    #[test]
    fn shapes_past_the_threadgroup_memory_do_not_fit() {
        let shape = |positions, parts, lanes| Shape::new(positions, Hold::Bf16, parts, lanes);
        assert!(shape(16, 16, 1).fits(SpecLayout::RowBlocks));
        // Gate and up keep twice the sums.
        assert!(!shape(16, 16, 1).fits(SpecLayout::GateUp));
        assert!(shape(16, 8, 1).fits(SpecLayout::GateUp));
        assert!(!shape(16, 8, 3).fits(SpecLayout::RowBlocks));
        assert!(shape(16, 4, 3).fits(SpecLayout::RowBlocks));
        assert!(!shape(12, 4, 1).fits(SpecLayout::RowBlocks));
        assert!(!shape(8, 3, 1).fits(SpecLayout::RowBlocks));
        let simd = |positions, parts| Shape::new(positions, Hold::Simd, parts, 1);
        assert!(simd(8, 8).fits(SpecLayout::GateUp) && !simd(8, 16).fits(SpecLayout::GateUp));
        assert!(simd(16, 8).fits(SpecLayout::RowBlocks) && !simd(4, 8).fits(SpecLayout::RowBlocks));
    }

    #[test]
    fn whole_tiles_cover_every_matrix_of_the_model() {
        let shape = EIGHT[0].1;
        for rows in [32, 1024, 4096, 8192, 12_288, 248_320] {
            assert_eq!(
                shape.groups(rows).map(|groups| groups * OUTPUTS),
                Some(rows)
            );
        }
        assert_eq!(shape.groups(48), None);
        assert_eq!(shape.groups(0), None);
    }
}
