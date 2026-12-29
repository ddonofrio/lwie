//! The recurrent state of a prompt: the forms on the processor against f64.

use lwie_qwen4_metal::prompt::state::{by_blocks, by_rows, distance, exact, Keys, Rows, HEAD};

struct Random(u64);

impl Random {
    fn value(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

struct Text {
    keys: Vec<f32>,
    queries: Vec<f32>,
    values: Vec<f32>,
    decays: Vec<f32>,
    betas: Vec<f32>,
}

impl Text {
    /// Keys and queries that stay near those of the rows before, as in a text, and
    /// decays between `slow` and one.
    fn new(rows: usize, near: f32, slow: f32) -> Self {
        let mut random = Random(9);
        let mut line = |scale: f32, unit: bool| {
            let mut values: Vec<f32> = Vec::with_capacity(rows * HEAD);
            for row in 0..rows {
                let mut next: Vec<f32> = (0..HEAD)
                    .map(|at| {
                        let before = if row == 0 {
                            0.0
                        } else {
                            values[(row - 1) * HEAD + at]
                        };
                        near * before + scale * random.value()
                    })
                    .collect();
                if unit {
                    let size = next.iter().map(|value| value * value).sum::<f32>().sqrt();
                    next.iter_mut().for_each(|value| *value /= size);
                }
                values.extend(next);
            }
            values
        };
        let (keys, queries, values) = (line(0.1, true), line(0.1, true), line(1.0, false));
        let decays = (0..rows)
            .map(|_| 1.0 - (1.0 - slow) * random.value().abs())
            .collect();
        let betas = (0..rows).map(|_| random.value().abs()).collect();
        Self {
            keys,
            queries,
            values,
            decays,
            betas,
        }
    }

    fn part(&self, from: usize, to: usize) -> Rows<'_> {
        let rows = |values| &<Vec<f32> as AsRef<[f32]>>::as_ref(values)[from * HEAD..to * HEAD];
        Rows {
            keys: rows(&self.keys),
            queries: rows(&self.queries),
            values: rows(&self.values),
            decays: &self.decays[from..to],
            betas: &self.betas[from..to],
        }
    }
}

/// The distance of the state and of what the rows read, for each form.
fn distances(title: &str, text: &Text, chunks: &[usize]) -> Vec<(&'static str, f64, f64)> {
    let forms: [(&str, Option<Keys>); 4] = [
        ("by rows", None),
        ("blocks, whole keys", Some(Keys::Whole)),
        ("blocks, keys in halves", Some(Keys::Halves)),
        ("blocks, BF16 keys", Some(Keys::Rounded)),
    ];
    let through = |advance: &mut dyn FnMut(&Rows<'_>)| {
        let mut from = 0;
        for &rows in chunks {
            advance(&text.part(from, from + rows));
            from += rows;
        }
    };
    let (mut state, mut lines) = (vec![0.0; HEAD * HEAD], Vec::new());
    through(&mut |rows| lines.extend(exact(rows, &mut state)));
    forms
        .into_iter()
        .map(|(name, form)| {
            let (mut own, mut read) = (vec![0.0; HEAD * HEAD], Vec::new());
            through(&mut |rows| {
                read.extend(match form {
                    None => by_rows(rows, &mut own),
                    Some(keys) => by_blocks(rows, &mut own, keys),
                })
            });
            let found = (name, distance(&state, &own), distance(&lines, &read));
            println!("{title}; {name}: state {:.1}, rows {:.1}", found.1, found.2);
            found
        })
        .collect()
}

#[test]
fn blocks_are_as_near_to_f64_as_rows() {
    for (name, near, slow) in [
        ("near keys, slow decay", 0.9, 0.999),
        ("other keys, fast decay", 0.0, 0.5),
        ("equal keys", 1.0, 0.9999),
    ] {
        let text = Text::new(700, near, slow);
        let found = distances(name, &text, &[512, 187, 1]);
        for (form, state, rows) in &found[1..3] {
            assert!(
                *state <= found[0].1.max(24.0) && *rows <= found[0].2.max(24.0),
                "{form}"
            );
        }
    }
}

/// The distance of the state after 256 rows and after each doubling of them, up to
/// 32,768. An error that the decay did not forget would grow with them. `cargo test --release --test prompt_state -- --ignored --nocapture`
/// with `RUSTFLAGS=-Ctarget-cpu=native` takes five minutes on four cores.
#[test]
#[ignore = "takes minutes, and shows how the forms drift"]
fn the_forms_over_a_long_prompt() {
    std::thread::scope(|scope| {
        for (near, slow) in [(0.9, 0.999), (0.9, 0.999_99), (0.9, 0.9), (1.0, 0.9999)] {
            scope.spawn(move || {
                let text = Text::new(32 * 1024, near, slow);
                let (mut state, mut own) = (vec![0.0; HEAD * HEAD], vec![vec![0.0; HEAD * HEAD]; 2]);
                let mut from = 0;
                for to in (8..=15).map(|power| 1 << power) {
                    let mut apart = [0.0; 2];
                    while from < to {
                        let rows = text.part(from, (from + 2048).min(to));
                        let lines = exact(&rows, &mut state);
                        for ((state, apart), form) in own.iter_mut().zip(&mut apart).zip([Keys::Halves, Keys::Rounded]) {
                            *apart = distance(&lines, &by_blocks(&rows, state, form));
                        }
                        from += rows.decays.len();
                    }
                    println!("keys {near}, decays from {slow}, {to} rows: in halves, state {:.1} and rows {:.1}; BF16, state {:.0} and rows {:.0}",
                        distance(&state, &own[0]), apart[0], distance(&state, &own[1]), apart[1]);
                }
            });
        }
    });
}
