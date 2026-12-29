#[path = "fixtures/qwen35.rs"]
mod fixture;

use lwie::{
    decode_workspace::Persistent,
    model_bindings::{Bindings, BoundMixer},
};

#[test]
fn shared_buffer_table_binds_all_427_tensors_to_the_right_roles() {
    let mut directory = fixture::directory();
    directory.tensors.reverse();
    let limit = 2 * 1024 * 1024 * 1024;
    let bindings = Bindings::new(&directory, 16, limit).unwrap();
    let weights_base = bindings.workspace.buffer_lengths().len();
    assert_eq!(bindings.uploads().len(), 427);
    assert_eq!(bindings.layers().len(), 32);

    let assert_binding = |name, destination| {
        let expected = directory
            .tensors
            .iter()
            .find(|t| t.name.as_str() == name)
            .unwrap();
        let upload = bindings
            .uploads()
            .iter()
            .find(|item| item.destination == destination)
            .unwrap();
        assert_eq!(
            (upload.source_offset, upload.byte_len as u64),
            (expected.offset, expected.bytes)
        );
    };
    assert_binding("token_embd.weight", bindings.embedding.whole());
    assert_binding("output.weight", bindings.output);
    assert_binding("blk.0.ffn_up.weight", bindings.layers()[0].ffn_up);
    let BoundMixer::Recurrent { weights, work } = &bindings.layers()[0].mixer else {
        panic!()
    };
    assert_binding("blk.0.attn_gate.weight", weights.z);
    assert_binding("blk.0.ssm_beta.weight", weights.beta);
    assert!(work.history.buffer < weights_base);
    let BoundMixer::Attention { weights, work } = &bindings.layers()[3].mixer else {
        panic!()
    };
    assert_binding("blk.3.attn_k.weight", weights.key);
    assert!(work.key_cache.buffer < weights_base);

    for item in bindings.uploads() {
        let is_ffn_pair = bindings
            .layers()
            .iter()
            .any(|l| item.destination == l.ffn_gate || item.destination == l.ffn_up);
        assert_eq!(item.split_ffn, cfg!(feature = "split-ffn") && is_ffn_pair);
        let buffer = item.destination.buffer;
        assert!(buffer >= weights_base);
        assert!(item.destination.byte_offset + item.byte_len <= bindings.buffer_lengths()[buffer]);
    }
    assert!(bindings
        .buffer_lengths()
        .iter()
        .all(|length| *length <= limit));
}

/// The persistent slices every layer's binding reads: what a step of the
/// selected sequence touches.
fn bound_state(bindings: &Bindings) -> Vec<lwie::metal::Slice> {
    bindings
        .layers()
        .iter()
        .flat_map(|l| match &l.mixer {
            BoundMixer::Recurrent { work, .. } => [work.history, work.state],
            BoundMixer::Attention { work, .. } => [work.key_cache, work.value_cache],
        })
        .collect()
}

fn owned_state(bindings: &Bindings, s: usize) -> Vec<lwie::metal::Slice> {
    bindings
        .workspace
        .persistent_of(s)
        .unwrap()
        .iter()
        .flat_map(|p| match *p {
            Persistent::Recurrent { history, state } => [history.start, state.start],
            Persistent::Attention { key, value } => [key.start, value.start],
        })
        .collect()
}

#[test]
fn selecting_a_sequence_moves_every_layer_onto_its_state_and_nothing_else() {
    let directory = fixture::directory();
    let limit = 2 * 1024 * 1024 * 1024;
    let single = Bindings::new(&directory, 16, limit).unwrap();
    let mut bindings = Bindings::with_sequences(&directory, 16, limit, 2).unwrap();
    assert_eq!(bound_state(&bindings), owned_state(&bindings, 0));
    // Weights sit after the larger workspace, with the same roles.
    assert_eq!(bindings.uploads().len(), single.uploads().len());
    bindings.select(1).unwrap();
    assert_eq!(bindings.workspace.selected(), 1);
    assert_eq!(bound_state(&bindings), owned_state(&bindings, 1));
    assert!(bound_state(&bindings)
        .iter()
        .all(|s| !owned_state(&bindings, 0).contains(s)));
    // Scratch, weights and every other binding are unchanged by the selection.
    let scratch = |b: &Bindings| {
        b.layers()
            .iter()
            .map(|l| match &l.mixer {
                BoundMixer::Recurrent { work, weights } => {
                    (work.qkv, work.mixed, work.output, weights.qkv)
                }
                BoundMixer::Attention { work, weights } => {
                    (work.query_gate, work.mixed, work.output, weights.key)
                }
            })
            .collect::<Vec<_>>()
    };
    let before = scratch(&bindings);
    bindings.select(0).unwrap();
    assert_eq!(scratch(&bindings), before);
    assert_eq!(bound_state(&bindings), owned_state(&bindings, 0));
    assert!(bindings.select(2).is_err());
    assert_eq!(bound_state(&bindings), owned_state(&bindings, 0));
    assert_eq!(bindings.reset_ranges().count(), 48);
}

#[test]
fn rejects_metadata_or_limits_before_binding_the_model() {
    let mut directory = fixture::directory();
    assert!(Bindings::new(&directory, 8, 1024).is_err());
    directory.tensors[0].bytes = 0;
    assert!(Bindings::new(&directory, 8, 2 * 1024 * 1024 * 1024).is_err());
}
