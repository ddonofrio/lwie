use lwie::{
    delta::delta_step,
    delta_inputs::{delta_gate, normalize_qk},
};

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

#[test]
fn normalization_is_per_head_and_adds_epsilon_to_the_sum() {
    let mut qk = [3., 4., 1., 0., 0., 0., 0., 2.];
    normalize_qk(&mut qk, 2, 1.).unwrap();
    for (&actual, expected) in qk.iter().zip([
        3. / 26_f32.sqrt(),
        4. / 26_f32.sqrt(),
        1. / 2_f32.sqrt(),
        0.,
        0.,
        0.,
        0.,
        2. / 5_f32.sqrt(),
    ]) {
        close(actual, expected);
    }
    let old = qk;
    assert!(normalize_qk(&mut qk, 3, 1.).is_err());
    assert!(normalize_qk(&mut qk, 2, 0.).is_err());
    assert_eq!(qk, old);
}

#[test]
fn transformed_gates_cover_zero_and_extreme_logits() {
    let (log_decay, beta) = delta_gate(1., -1., -2., 0.);
    close(log_decay, -2. * 2_f32.ln());
    close(log_decay.exp(), 0.25);
    close(beta, 0.5);

    let (log_decay, beta) = delta_gate(1000., 0., -1., -1000.);
    assert_eq!((log_decay, beta), (-1000., 0.));
    let (log_decay, beta) = delta_gate(-1000., 0., -1., 1000.);
    assert_eq!((log_decay, beta), (0., 1.));
}

#[test]
fn second_token_observes_distinct_history_and_gate_per_head() {
    let eps = 1e-6;
    let mut qk = [1., 0., 1., 0., 0., 1., 0., 1.];
    normalize_qk(&mut qk, 2, eps).unwrap();
    let unit = (1.0_f32 + eps).sqrt().recip();
    let mut states = [[0.; 4]; 2];
    let mut out = [[0.; 2]; 2];
    for head in 0..2 {
        let start = 4 * head;
        let (log_decay, beta) = delta_gate(0., 0., -1., 0.);
        delta_step(
            &mut states[head],
            &qk[start..start + 2],
            &qk[start + 2..start + 4],
            &[(head + 1) as f32 * 2., 0.],
            log_decay,
            beta,
            &mut out[head],
        )
        .unwrap();
        close(out[head][0], (head + 1) as f32 * unit * unit / 2_f32.sqrt());
    }
    for (head, a) in [-1., -2.].into_iter().enumerate() {
        let start = 4 * head;
        let (log_decay, beta) = delta_gate(0., 0., a, -1000.);
        delta_step(
            &mut states[head],
            &qk[start..start + 2],
            &qk[start + 2..start + 4],
            &[0., 0.],
            log_decay,
            beta,
            &mut out[head],
        )
        .unwrap();
        let entry = (head + 1) as f32 * unit * if head == 0 { 0.5 } else { 0.25 };
        close(states[head][head], entry);
        close(states[head][1 - head], 0.);
        close(out[head][0], entry * unit / 2_f32.sqrt());
    }
}
