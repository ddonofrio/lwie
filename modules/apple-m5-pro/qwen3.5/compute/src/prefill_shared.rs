//! One expansion of each weight tensor for several prompt blocks.
//!
//! Every block of a prompt expands the same tensors in the same order. The
//! hybrid encoder records the dispatches of neighbouring blocks, each with its
//! own workspace, and this module interleaves them: an expansion, then the work
//! up to the next expansion for every block in prompt order. A block reads the
//! caches and recurrent state of the block before it at one point of a layer,
//! where that block has already written them. The dispatches and their operands
//! do not change, so the results are bit-equal.
use std::io;
use super::hybrid::{Stage, StagedWeights};
use crate::metal::{Encoder, Kernel, Slice};
use crate::native_encoder::MetalEncoder;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Op {
    /// The profile label of the work that follows.
    Mark((u32, u32), Stage),
    Weights(StagedWeights, Slice),
    Dispatch { kernel: Kernel, groups: u32, threads: u32, bindings: Vec<Slice>, inline: Option<(usize, Vec<u8>)> },
    DeviceQueries { groups: u32, inputs: [Slice; 4], packed: Slice, params: [u8; 8] },
    #[cfg(feature = "sequences")]
    RecurrentInputs([Slice; 7], u32),
    Barrier,
}

/// Where the hybrid encoder sends its work.
pub(super) enum Target<'a> {
    Live(MetalEncoder<'a>),
    Record(std::cell::RefMut<'a, Vec<Op>>),
}

impl Encoder for Target<'_> {
    fn dispatch(&mut self, kernel: Kernel, groups: u32, threads: u32, bindings: &[Slice],
        inline: Option<(usize, &[u8])>) -> io::Result<()>
    {
        match self {
            Self::Live(e) => e.dispatch(kernel, groups, threads, bindings, inline),
            Self::Record(ops) => {
                ops.push(Op::Dispatch { kernel, groups, threads, bindings: bindings.to_vec(),
                    inline: inline.map(|(index, bytes)| (index, bytes.to_vec())) });
                Ok(())
            }
        }
    }

    fn buffer_barrier(&mut self) -> io::Result<()> {
        match self {
            Self::Live(e) => e.buffer_barrier(),
            Self::Record(ops) => { ops.push(Op::Barrier); Ok(()) }
        }
    }
}

impl Target<'_> {
    pub(super) fn dispatch_device_query_attention(&mut self, groups: u32, inputs: [Slice; 4], packed: Slice,
        params: &[u8; 8]) -> io::Result<()>
    {
        match self {
            Self::Live(e) => e.dispatch_device_query_attention(groups, inputs, packed, params),
            Self::Record(ops) => {
                ops.push(Op::DeviceQueries { groups, inputs, packed, params: *params });
                Ok(())
            }
        }
    }

    #[cfg(feature = "sequences")]
    pub(super) fn prepare_recurrent_inputs(&mut self, bindings: [Slice; 7], ring_start: u32) -> io::Result<()> {
        match self {
            Self::Live(e) => e.prepare_recurrent_inputs(bindings, ring_start),
            Self::Record(ops) => { ops.push(Op::RecurrentInputs(bindings, ring_start)); Ok(()) }
        }
    }
}

/// Interleave recorded blocks between their common expansions. Blocks whose
/// expansions differ run one after the other, as recorded.
pub(super) fn interleave(blocks: Vec<Vec<Op>>) -> Vec<Op> {
    let expansions = |block: &Vec<Op>| block.iter().filter(|op| matches!(op, Op::Weights(..))).cloned().collect::<Vec<_>>();
    let shared = blocks.windows(2).all(|pair| expansions(&pair[0]) == expansions(&pair[1]));
    let size = blocks.iter().map(Vec::len).sum::<usize>();
    let mut order = Vec::with_capacity(size + size / 4);
    if !shared {
        for block in blocks {
            order.extend(block);
            order.push(Op::Barrier);
        }
        return order;
    }
    let mut blocks = blocks.into_iter().map(|ops| ops.into_iter().peekable()).collect::<Vec<_>>();
    while blocks.iter_mut().any(|ops| ops.peek().is_some()) {
        for (index, ops) in blocks.iter_mut().enumerate() {
            if let Some(expansion) = ops.next_if(|op| matches!(op, Op::Weights(..))) {
                if index == 0 { order.push(expansion); }
            }
            while let Some(op) = ops.next_if(|op| !matches!(op, Op::Weights(..))) { order.push(op); }
            order.push(Op::Barrier);
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(byte_offset: usize) -> Slice { Slice { buffer: 0, byte_offset } }
    fn weights(source: usize) -> Op { Op::Weights(StagedWeights { source: at(source), layout: 0, m: 64, k: 64 }, at(0)) }
    fn work(id: usize) -> Op {
        Op::Dispatch { kernel: Kernel::PrefillHalfTile64, groups: 1, threads: 1, bindings: vec![at(id)], inline: None }
    }

    #[test]
    fn blocks_share_expansions_and_keep_their_order() {
        let block = |id| vec![work(id), weights(1), Op::Barrier, work(id + 1), weights(2), work(id + 2)];
        assert_eq!(interleave(vec![block(10), block(20)]), [
            work(10), Op::Barrier, work(20), Op::Barrier,
            weights(1), Op::Barrier, work(11), Op::Barrier, Op::Barrier, work(21), Op::Barrier,
            weights(2), work(12), Op::Barrier, work(22), Op::Barrier,
        ]);
    }

    #[test]
    fn blocks_with_other_expansions_run_as_recorded() {
        let blocks = [vec![weights(1), work(1)], vec![weights(2), work(2)]];
        assert_eq!(interleave(blocks.to_vec()), [weights(1), work(1), Op::Barrier, weights(2), work(2), Op::Barrier]);
    }
}
