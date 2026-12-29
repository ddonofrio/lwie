use lwie::{
    attention_dispatch::{Encoder, Kernel, Slice},
    recurrent_dispatch::{RecurrentDispatch, Weights, Workspace},
};
use std::io;

#[derive(Debug, PartialEq, Eq)]
enum Call {
    Dispatch(Kernel, u32, u32, Vec<Slice>, Option<(usize, Vec<u8>)>),
    Barrier,
}

#[derive(Default)]
struct Log {
    calls: Vec<Call>,
    fail_at: Option<usize>,
}
impl Encoder for Log {
    fn dispatch(
        &mut self,
        k: Kernel,
        groups: u32,
        lanes: u32,
        buffers: &[Slice],
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        self.record(Call::Dispatch(
            k,
            groups,
            lanes,
            buffers.to_vec(),
            inline.map(|(i, b)| (i, b.to_vec())),
        ))
    }
    fn buffer_barrier(&mut self) -> io::Result<()> {
        self.record(Call::Barrier)
    }
}
impl Log {
    fn record(&mut self, call: Call) -> io::Result<()> {
        if self.fail_at == Some(self.calls.len()) {
            return Err(io::Error::other("Synthetic encoder error"));
        }
        self.calls.push(call);
        Ok(())
    }
}

fn buf(buffer: usize) -> Slice {
    Slice {
        buffer,
        byte_offset: buffer * 256,
    }
}
fn fixture() -> (Weights, Workspace) {
    (
        Weights {
            qkv: buf(1),
            z: buf(2),
            alpha: buf(3),
            beta: buf(4),
            convolution: buf(5),
            dt_bias: buf(6),
            a: buf(7),
            norm: buf(8),
            output: buf(9),
        },
        Workspace {
            input: buf(10),
            qkv: buf(11),
            z: buf(12),
            alpha: buf(13),
            beta: buf(14),
            history: buf(15),
            gates: buf(16),
            state: buf(17),
            mixed: buf(18),
            output: buf(19),
        },
    )
}

#[test]
fn five_tokens_reuse_state_and_temporaries_and_wrap_the_raw_history() {
    use Call::{Barrier, Dispatch};
    use Kernel::{Convolution, DeltaInputs, DeltaOutput, DeltaStep, Q8MatVec};
    let (weights, work) = fixture();
    let epsilon = 1e-6_f32;
    let plan = RecurrentDispatch::new(5, epsilon).unwrap();
    let mut log = Log::default();
    let params = |rows: u32| Some((3, [rows.to_le_bytes(), 128_u32.to_le_bytes()].concat()));
    for (position, slot) in [0_u32, 1, 2, 0, 1].into_iter().enumerate() {
        let start = log.calls.len();
        plan.encode(&mut log, &weights, &work, position).unwrap();
        assert_eq!(
            &log.calls[start..],
            &[
                Dispatch(
                    Q8MatVec,
                    2048,
                    128,
                    vec![buf(1), buf(10), buf(11)],
                    params(8192)
                ),
                Dispatch(
                    Q8MatVec,
                    1024,
                    128,
                    vec![buf(2), buf(10), buf(12)],
                    params(4096)
                ),
                #[cfg(not(feature = "recurrent-gates-fused"))]
                Dispatch(Q8MatVec, 8, 128, vec![buf(3), buf(10), buf(13)], params(32)),
                #[cfg(not(feature = "recurrent-gates-fused"))]
                Dispatch(Q8MatVec, 8, 128, vec![buf(4), buf(10), buf(14)], params(32)),
                #[cfg(feature = "recurrent-gates-fused")]
                Dispatch(
                    Kernel::RecurrentGatePair,
                    16,
                    128,
                    vec![buf(3), buf(4), buf(10), buf(13), buf(14)],
                    None
                ),
                Barrier,
                Dispatch(
                    Convolution,
                    64,
                    128,
                    vec![buf(11), buf(15), buf(5)],
                    Some((3, slot.to_le_bytes().to_vec()))
                ),
                Barrier,
                Dispatch(
                    DeltaInputs,
                    32,
                    32,
                    vec![buf(11), buf(13), buf(14), buf(6), buf(7), buf(16)],
                    Some((6, epsilon.to_le_bytes().to_vec()))
                ),
                Barrier,
                Dispatch(
                    DeltaStep,
                    1024,
                    128,
                    vec![buf(11), buf(16), buf(17), buf(18)],
                    None
                ),
                Barrier,
                Dispatch(
                    DeltaOutput,
                    32,
                    32,
                    vec![buf(18), buf(12), buf(8)],
                    Some((3, epsilon.to_le_bytes().to_vec()))
                ),
                Barrier,
                Dispatch(
                    Q8MatVec,
                    1024,
                    128,
                    vec![buf(9), buf(18), buf(19)],
                    params(4096)
                ),
                Barrier,
            ]
        );
    }
}

#[test]
fn invalid_position_and_invalid_config_never_encode() {
    let (weights, work) = fixture();
    let mut log = Log::default();
    assert!(RecurrentDispatch::new(0, 1e-6).is_err());
    assert!(RecurrentDispatch::new(1, f32::NAN).is_err());
    assert!(RecurrentDispatch::new(1, 0.0).is_err());
    assert!(RecurrentDispatch::new(1, 1e-6)
        .unwrap()
        .encode(&mut log, &weights, &work, 1)
        .is_err());
    assert!(log.calls.is_empty());
}

#[test]
fn encoder_error_stops_before_dependent_work() {
    let (weights, work) = fixture();
    let mut log = Log {
        calls: Vec::new(),
        fail_at: Some(4),
    };
    let err = RecurrentDispatch::new(2, 1e-6)
        .unwrap()
        .encode(&mut log, &weights, &work, 0)
        .unwrap_err();
    assert_eq!(err.to_string(), "Synthetic encoder error");
    assert_eq!(log.calls.len(), 4);
}
