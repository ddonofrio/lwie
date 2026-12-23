#[path = "fixtures/qwen35.rs"]
mod fixture;

use lwie::{
    forward::DecodeDispatch,
    metal::{Encoder, Kernel, Slice},
    model_bindings::Bindings,
};
use std::io;

#[derive(Default)]
struct Log {
    kernels: Vec<Kernel>,
    rms: Vec<(Slice, Slice, [u8; 8])>,
    barriers: usize,
}

impl Encoder for Log {
    fn dispatch(
        &mut self,
        kernel: Kernel,
        _groups: u32,
        _threads: u32,
        buffers: &[Slice],
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        self.kernels.push(kernel);
        #[cfg(feature = "ffn-down-tile")]
        if kernel == Kernel::FfnDownTile {
            assert_eq!((_groups, _threads, buffers.len()), (256, 128, 3));
            assert!(inline.is_none());
        }
        if kernel == Kernel::ResidualRms {
            let (index, bytes) = inline.unwrap();
            assert_eq!(index, 4);
            self.rms
                .push((buffers[2], buffers[1], bytes.try_into().unwrap()));
        }
        Ok(())
    }

    fn buffer_barrier(&mut self) -> io::Result<()> {
        self.barriers += 1;
        Ok(())
    }
}

#[test]
fn two_positions_cross_all_layers_and_end_at_output_norm() {
    let model = Bindings::new(&fixture::directory(), 3, 2 * 1024 * 1024 * 1024).unwrap();
    let dispatch = DecodeDispatch::new(&model, 1e-6).unwrap();
    for position in 0..2 {
        let mut log = Log::default();
        dispatch.encode_hidden(&mut log, &model, position).unwrap();
        let count = |k| log.kernels.iter().filter(|&&other| k == other).count();
        assert_eq!(count(Kernel::ResidualRms), 65);
        assert_eq!(count(Kernel::DeltaStep), 24);
        let fp16 = lwie::attention_inputs::KV_FP16_ENABLED;
        let chunked = cfg!(feature = "attention-chunked");
        assert_eq!(
            count(Kernel::Attention),
            if fp16 || chunked { 0 } else { 8 }
        );
        #[cfg(feature = "kv-fp16")]
        if fp16 {
            assert_eq!(count(Kernel::AttentionF16), if chunked { 0 } else { 8 });
        }
        #[cfg(feature = "attention-chunked")]
        {
            // The default reader runs the split kernels (bit-identical to the serial ones).
            let reader = if fp16 {
                Kernel::AttentionChunksSplitF16
            } else {
                Kernel::AttentionChunksSplit
            };
            assert_eq!(count(reader), 8);
            assert_eq!(
                count(Kernel::AttentionMergeSplit) + count(Kernel::AttentionMerge),
                0,
                "two positions fit one chunk"
            );
        }
        assert_eq!(count(Kernel::FfnGateUp), 32);
        #[cfg(feature = "ffn-down-tile")]
        assert_eq!(
            count(Kernel::FfnDownTile),
            if cfg!(feature = "batch-verify") {
                0
            } else {
                32
            }
        );
        assert_eq!(log.kernels.first(), Some(&Kernel::ResidualRms));
        assert_eq!(log.kernels.last(), Some(&Kernel::ResidualRms));
        assert_eq!(log.rms[0].0, model.layers()[0].norm);
        assert_eq!(log.rms[0].1, model.workspace.hidden().start);
        assert_eq!(&log.rms[0].2[4..], &0_u32.to_le_bytes());
        for i in 0..32 {
            assert_eq!(log.rms[1 + i * 2].0, model.layers()[i].post_attention_norm);
            let next_norm = model
                .layers()
                .get(i + 1)
                .map_or(model.output_norm, |l| l.norm);
            assert_eq!(log.rms[2 + i * 2].0, next_norm);
            assert_eq!(&log.rms[2 + i * 2].2[4..], &1_u32.to_le_bytes());
        }
        assert_eq!(
            log.barriers,
            65 + 24 * 6 + 8 * (4 + usize::from(fp16)) + 32 * 2
        );
    }
    let mut log = Log::default();
    assert!(dispatch.encode_hidden(&mut log, &model, 3).is_err());
    assert!(log.kernels.is_empty());
}

#[test]
fn token_entry_places_embedding_before_the_hidden_schedule() {
    let model = Bindings::new(&fixture::directory(), 3, 2 * 1024 * 1024 * 1024).unwrap();
    let dispatch = DecodeDispatch::new(&model, 1e-6).unwrap();
    let mut log = Log::default();
    assert!(dispatch.encode_token(&mut log, &model, 0, 248_320).is_err());
    assert!(dispatch.encode_token(&mut log, &model, 3, 1).is_err());
    assert!(log.kernels.is_empty());
    dispatch.encode_token(&mut log, &model, 0, 123).unwrap();
    assert_eq!(&log.kernels[..2], &[Kernel::Embedding, Kernel::ResidualRms]);
}

#[test]
fn greedy_pass_projects_then_reduces_the_vocabulary_to_one_id() {
    let model = Bindings::new(&fixture::directory(), 3, 2 * 1024 * 1024 * 1024).unwrap();
    let dispatch = DecodeDispatch::new(&model, 1e-6).unwrap();
    let mut log = Log::default();
    dispatch.encode_greedy(&mut log, &model, 0, 123).unwrap();
    #[cfg(any(not(feature = "vocab-prune"), feature = "batch-verify"))]
    let tail = &[
        Kernel::ResidualRms,
        Kernel::Q8MatVec,
        Kernel::ArgmaxTiles,
        Kernel::ArgmaxFinal,
    ][..];
    #[cfg(all(feature = "vocab-prune", not(feature = "batch-verify")))]
    let tail = &[
        Kernel::ResidualRms,
        Kernel::VocabNorm,
        Kernel::VocabHigh,
        Kernel::VocabSeedTile,
        Kernel::VocabSeedAll,
        Kernel::VocabExactSeed,
        Kernel::VocabExactKept,
        Kernel::ArgmaxTiles,
        Kernel::ArgmaxFinal,
    ][..];
    assert!(log.kernels.ends_with(tail));
}
