//! Exact multi-position Q8_0 projections for the speculative step.
//!
//! One dispatch reads each weight once and computes N positions. Every output
//! column equals, bit for bit, what the single-position kernel of the same
//! layout gives for that column: the kernels in `spec_q8.metal` keep its lane
//! mapping and FMA order, and a SIMD group owns several rows so that each
//! activation load serves all of them.
use std::io;

use crate::metal::{Encoder, Kernel, Slice, SpecLayout, SpecWidth};

/// How an instance spreads its work; see `spec_q8.metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Shape {
    /// Output rows each SIMD group owns.
    pub rows: u32,
    /// Where a block's weights and activations wait (the template's H).
    pub hold: u32,
    /// SIMD groups per threadgroup.
    pub simds: u32,
    /// Position groups per threadgroup (the template's G): SIMD groups that
    /// share rows and split the positions.
    pub split: u32,
}

impl Shape {
    pub(crate) const fn new(rows: u32, hold: u32, simds: u32, split: u32) -> Self {
        Self {
            rows,
            hold,
            simds,
            split,
        }
    }
    pub(crate) const fn rows_per_group(self) -> u32 {
        self.simds / self.split * self.rows
    }
    pub(crate) const fn threads(self) -> u32 {
        self.simds * 32
    }
}

const fn s(rows: u32, hold: u32, simds: u32, split: u32) -> Shape {
    Shape::new(rows, hold, simds, split)
}

/// The shape of each table instance, by layout then width (2, 4, 5, 6, 8, 16), the
/// fastest measured in place on the M5 Pro. This table is the one source of
/// the template instantiations; see `instances`.
pub(crate) const SHAPES: [[Shape; 6]; 4] = [
    [
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 1, 4, 1),
        s(2, 0, 8, 2),
        s(4, 1, 16, 4),
    ],
    [
        s(1, 0, 4, 1),
        s(1, 0, 4, 1),
        s(1, 0, 4, 1),
        s(1, 0, 4, 1),
        s(1, 0, 8, 2),
        s(2, 1, 16, 4),
    ],
    [
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 1, 4, 1),
        s(4, 1, 8, 2),
        s(4, 1, 16, 4),
    ],
    [
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 0, 4, 1),
        s(2, 1, 4, 1),
        s(4, 1, 16, 4),
    ],
];

pub(crate) fn shape(layout: SpecLayout, width: SpecWidth) -> Shape {
    SHAPES[layout.index()][width.index()]
}

/// One explicit instantiation of a layout's template, for `positions` in all.
pub(crate) fn instance(name: &str, layout: SpecLayout, positions: usize, shape: Shape) -> String {
    let args = match layout {
        SpecLayout::RowBlocks | SpecLayout::DownTile => "LWIE_SPEC_ONE_ARGS",
        SpecLayout::GateUp | SpecLayout::Vocab => "LWIE_SPEC_TWO_ARGS",
    };
    let Shape {
        rows, hold, split, ..
    } = shape;
    format!(
        "template [[host_name(\"{name}\")]] kernel void {}<{}, {rows}, {hold}, {split}>({args});\n",
        layout.template(),
        positions / split as usize
    )
}

/// The instantiations behind `metal::SPEC_ENTRIES`, appended to the library.
pub(crate) fn instances() -> String {
    let mut out = String::new();
    for layout in SpecLayout::ALL {
        for width in SpecWidth::ALL {
            out.push_str(&instance(
                crate::metal::SPEC_ENTRIES[layout.index()][width.index()],
                layout,
                width.positions(),
                shape(layout, width),
            ));
        }
    }
    out
}

/// A projection of `rows` outputs over `columns` inputs, for N positions.
/// X holds N columns of `x_stride` floats and Y N columns of `y_stride`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Projection {
    pub layout: SpecLayout,
    pub width: SpecWidth,
    pub rows: u32,
    pub columns: u32,
    pub x_stride: u32,
    pub y_stride: u32,
}

impl Projection {
    /// Threadgroups for `shape`, refused unless they cover the rows exactly
    /// and every column is aligned for float4 loads.
    pub(crate) fn threadgroups_for(&self, shape: Shape) -> io::Result<u32> {
        let per = shape.rows_per_group();
        let fits = per > 0
            && shape.hold <= 1
            && shape.simds % shape.split == 0
            && self.width.positions() % shape.split as usize == 0
            && self.rows > 0
            && self.rows % per == 0
            && self.columns > 0
            && self.columns % 32 == 0
            && self.x_stride >= self.columns
            && self.x_stride % 4 == 0
            && self.y_stride >= self.rows
            && (self.layout != SpecLayout::DownTile || self.rows % 4 == 0);
        if !fits {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid multi-position projection shape",
            ));
        }
        Ok(self.rows / per)
    }

    pub(crate) fn threadgroups(&self) -> io::Result<u32> {
        if !SpecWidth::ALL.contains(&self.width) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "The exact products end at sixteen positions",
            ));
        }
        self.threadgroups_for(shape(self.layout, self.width))
    }

    pub(crate) fn params_bytes(&self) -> [u8; 16] {
        let mut bytes = [0; 16];
        for (i, v) in [self.rows, self.columns / 32, self.x_stride, self.y_stride]
            .into_iter()
            .enumerate()
        {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    /// `weights` is one slice, or the gate and up planes, or the vocabulary's
    /// high and low planes.
    pub(crate) fn encode(
        &self,
        encoder: &mut impl Encoder,
        weights: &[Slice],
        x: Slice,
        y: Slice,
    ) -> io::Result<()> {
        self.launch(
            encoder,
            Kernel::Spec(self.layout, self.width),
            self.threadgroups()?,
            shape(self.layout, self.width).threads(),
            weights,
            x,
            y,
        )
    }

    /// The same product in the matrix units, near the exact one and not equal
    /// to it, for eight, sixteen or thirty-two positions.
    #[cfg(feature = "sequences")]
    pub(crate) fn encode_matrix(
        &self,
        encoder: &mut impl Encoder,
        weights: &[Slice],
        x: Slice,
        y: Slice,
    ) -> io::Result<()> {
        // The bounds and strides of the exact products. Every matrix that sixteen positions take, more do too.
        self.threadgroups_for(shape(self.layout, SpecWidth::Sixteen))?;
        let (groups, shape) = crate::spec_matrix::kernels(self.width)
            .map(|kernels| kernels[self.layout.index()].1)
            .and_then(|shape| Some((shape.groups(self.rows)?, shape)))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid matrix projection shape",
                )
            })?;
        self.launch(
            encoder,
            Kernel::SpecMatrix(self.layout, self.width),
            groups,
            shape.threads(),
            weights,
            x,
            y,
        )
    }

    /// `encode_matrix` over the FP16 positions that `Kernel::SpecRoundHalf` left at `x`.
    #[cfg(feature = "sequences")]
    pub(crate) fn encode_stored(
        &self,
        encoder: &mut impl Encoder,
        weights: &[Slice],
        x: Slice,
        y: Slice,
    ) -> io::Result<()> {
        self.threadgroups_for(shape(self.layout, SpecWidth::Sixteen))?;
        let (groups, shape) = crate::spec_matrix::table(self.width)
            .map(|i| crate::spec_matrix::STORED[i][self.layout.index()].1)
            .and_then(|shape| Some((shape.groups(self.rows)?, shape)))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid matrix projection shape",
                )
            })?;
        self.launch(
            encoder,
            Kernel::SpecStored(self.layout, self.width),
            groups,
            shape.threads(),
            weights,
            x,
            y,
        )
    }

    #[allow(clippy::too_many_arguments)] // One dispatch and its operands.
    fn launch(
        &self,
        encoder: &mut impl Encoder,
        kernel: Kernel,
        groups: u32,
        threads: u32,
        weights: &[Slice],
        x: Slice,
        y: Slice,
    ) -> io::Result<()> {
        let two = matches!(self.layout, SpecLayout::GateUp | SpecLayout::Vocab);
        let params = self.params_bytes();
        match (two, weights) {
            (false, [w]) => {
                encoder.dispatch(kernel, groups, threads, &[*w, x, y], Some((3, &params)))
            }
            (true, [a, b]) => {
                encoder.dispatch(kernel, groups, threads, &[*a, *b, x, y], Some((4, &params)))
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Wrong weight planes for the layout",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_point_is_instantiated_once_with_its_table_shape() {
        let text = instances();
        for layout in SpecLayout::ALL {
            for width in SpecWidth::ALL {
                let name = crate::metal::SPEC_ENTRIES[layout.index()][width.index()];
                let Shape {
                    rows, hold, split, ..
                } = shape(layout, width);
                let line = format!(
                    "[[host_name(\"{name}\")]] kernel void {}<{}, {rows}, {hold}, {split}>",
                    layout.template(),
                    width.positions() / split as usize
                );
                assert_eq!(text.matches(&line).count(), 1, "{name}");
            }
        }
        assert_eq!(text.lines().count(), 24);
    }

    #[test]
    fn widths_name_their_position_counts() {
        assert_eq!(
            SpecWidth::ALL.map(SpecWidth::positions),
            [2, 4, 5, 6, 8, 16]
        );
    }

    #[test]
    fn a_shape_the_groups_do_not_cover_exactly_is_refused() {
        let p = Projection {
            layout: SpecLayout::RowBlocks,
            width: SpecWidth::Four,
            rows: 4096,
            columns: 4096,
            x_stride: 4096,
            y_stride: 4096,
        };
        let per = shape(p.layout, p.width).rows_per_group();
        assert_eq!(p.threadgroups().unwrap(), 4096 / per);
        assert!(Projection { rows: 4095, ..p }.threadgroups().is_err());
        assert!(Projection { columns: 4080, ..p }.threadgroups().is_err());
        assert!(Projection {
            x_stride: 4097,
            ..p
        }
        .threadgroups()
        .is_err());
        assert!(Projection {
            y_stride: 1024,
            ..p
        }
        .threadgroups()
        .is_err());
        assert!(p.threadgroups_for(Shape::new(2, 0, 4, 3)).is_err());
        assert!(p.threadgroups_for(Shape::new(2, 2, 4, 1)).is_err());
    }

    #[test]
    fn a_split_threadgroup_shares_its_rows_between_position_groups() {
        assert_eq!(Shape::new(2, 0, 8, 2).rows_per_group(), 8);
        assert_eq!(Shape::new(2, 0, 8, 2).threads(), 256);
    }

    #[test]
    fn params_carry_rows_blocks_and_strides() {
        let p = Projection {
            layout: SpecLayout::Vocab,
            width: SpecWidth::Two,
            rows: 248_320,
            columns: 4096,
            x_stride: 4096,
            y_stride: 248_320,
        };
        let b = p.params_bytes();
        let word = |i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(
            [word(0), word(1), word(2), word(3)],
            [248_320, 128, 4096, 248_320]
        );
    }
}
