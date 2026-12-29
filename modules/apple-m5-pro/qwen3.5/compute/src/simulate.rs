//! Offline acceptance: how many proposed tokens a proposer would have had
//! accepted, computed from a dump of the model's greedy IDs without the GPU.
//!
//! The verifier accepts only the model's own greedy tokens, so for a proposer
//! that uses no model the outcome of every pass follows from the greedy
//! sequence alone. [`replay`] runs generation pass by pass as the engine
//! would: propose, judge through [`agreement`], observe what was emitted,
//! advance.
use crate::agreement::agreement;
use crate::propose::Proposer;
use std::io;

/// What one replay counted. The first output token comes from the prompt's
/// prefill and is not a pass; `emitted` counts the tokens the passes emitted,
/// one less than the output's length.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Replay {
    pub passes: usize,
    pub emitted: usize,
    /// Passes in which the proposer declined.
    pub declined: usize,
    pub proposed: usize,
    pub accepted: usize,
    /// `per_pass[k]`: passes that emitted exactly k tokens.
    pub per_pass: Vec<usize>,
    /// `widths[w]`: passes that consumed w positions (anchor included).
    pub widths: Vec<usize>,
}

impl Replay {
    pub fn mean_per_pass(&self) -> f64 {
        self.emitted as f64 / self.passes.max(1) as f64
    }

    /// Projected decode rate, excluding prefill: tokens emitted by passes over
    /// the sum of the cost of each pass at the width it used.
    pub fn tokens_per_second(&self, costs: &Costs) -> io::Result<f64> {
        let mut ms = 0.0;
        for (width, &count) in self.widths.iter().enumerate() {
            if count > 0 {
                ms += count as f64 * costs.at(width)?;
            }
        }
        Ok(self.emitted as f64 * 1000.0 / ms)
    }
}

fn bump(histogram: &mut Vec<usize>, index: usize) {
    if histogram.len() <= index {
        histogram.resize(index + 1, 0);
    }
    histogram[index] += 1;
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

/// Replay greedy generation of `output` after `prompt` with at most `n`
/// positions per pass. A pass never emits past the end of the dump: near the
/// end it uses `min(n, remaining)` positions, as the engine stops at its
/// token limit.
pub fn replay(
    prompt: &[u32],
    output: &[u32],
    proposer: &mut dyn Proposer,
    n: usize,
) -> io::Result<Replay> {
    if n == 0 {
        return Err(invalid("A pass has at least one position"));
    }
    if output.is_empty() {
        return Err(invalid("The dump has no output"));
    }
    let mut r = Replay::default();
    proposer.observe(prompt);
    proposer.observe(&output[..1]);
    let (mut done, mut guess, mut pass, mut model) = (1, Vec::new(), Vec::new(), Vec::new());
    while done < output.len() {
        let width = n.min(output.len() - done);
        proposer.propose(width - 1, &mut guess);
        if guess.len() > width - 1 {
            return Err(invalid("The proposer exceeded its maximum"));
        }
        pass.clear();
        pass.push(output[done - 1]);
        pass.extend_from_slice(&guess);
        // What the model yields at each position: its greedy token while the
        // consumed IDs are its own; past a wrong ID the dump cannot say, and
        // the acceptance rule never looks.
        model.clear();
        model.extend((0..pass.len()).map(|i| {
            if pass[1..=i] == output[done..done + i] {
                output[done + i]
            } else {
                u32::MAX
            }
        }));
        let verdict = agreement(&pass, &model)?;
        debug_assert_eq!(verdict.next, output[done + verdict.keep - 1]);
        proposer.feedback(guess.len(), verdict.keep - 1);
        proposer.observe(&output[done..done + verdict.keep]);
        done += verdict.keep;
        r.passes += 1;
        r.emitted += verdict.keep;
        r.proposed += guess.len();
        r.accepted += verdict.keep - 1;
        if guess.is_empty() {
            r.declined += 1;
        }
        bump(&mut r.per_pass, verdict.keep);
        bump(&mut r.widths, pass.len());
    }
    Ok(r)
}

/// The ceiling: a proposer that knows the model's future output, so each pass
/// emits `min(n, remaining)` tokens.
pub struct Oracle {
    sequence: Vec<u32>,
    seen: usize,
}

impl Oracle {
    pub fn new(prompt: &[u32], output: &[u32]) -> Self {
        Self {
            sequence: prompt.iter().chain(output).copied().collect(),
            seen: 0,
        }
    }
}

impl Proposer for Oracle {
    fn observe(&mut self, ids: &[u32]) {
        self.seen += ids.len();
    }
    fn propose(&mut self, max: usize, out: &mut Vec<u32>) {
        out.clear();
        let end = self.sequence.len().min(self.seen + max);
        out.extend_from_slice(&self.sequence[self.seen.min(end)..end]);
    }
}

/// Pass cost in milliseconds by number of positions, linear between the
/// given points.
#[derive(Clone, Debug)]
pub struct Costs {
    pub label: String,
    points: Vec<(usize, f64)>,
}

impl Costs {
    pub fn new(label: &str, mut points: Vec<(usize, f64)>) -> io::Result<Self> {
        points.sort_by_key(|p| p.0);
        if points.first().map(|p| p.0) != Some(1)
            || points.windows(2).any(|w| w[0].0 == w[1].0)
            || points.iter().any(|p| !(p.1 > 0.0))
        {
            return Err(invalid(
                "A cost table needs a positive cost for width 1 and one cost per width",
            ));
        }
        Ok(Self {
            label: label.to_owned(),
            points,
        })
    }

    /// Parse `1:30,2:34,...` (width:milliseconds).
    pub fn parse(label: &str, text: &str) -> io::Result<Self> {
        let points = text
            .split([',', '\n', ' '])
            .filter(|s| !s.trim().is_empty())
            .map(|item| {
                let (w, ms) = item
                    .trim()
                    .split_once(':')
                    .ok_or_else(|| invalid("Costs are width:ms"))?;
                Ok((
                    w.parse().map_err(|_| invalid("Bad width"))?,
                    ms.parse().map_err(|_| invalid("Bad cost"))?,
                ))
            })
            .collect::<io::Result<Vec<_>>>()?;
        Self::new(label, points)
    }

    /// Predicted, not measured: the midpoints of the step costs a code
    /// study predicted at short context (single step 30.0 ms measured).
    pub fn predicted_short() -> Self {
        Self::new(
            "predicted, short context",
            vec![(1, 30.0), (2, 34.0), (4, 34.5), (8, 39.0), (16, 58.5)],
        )
        .unwrap()
    }

    /// Predicted, not measured: that study's midpoints at 3,000 tokens of context
    /// (single step 36.4 ms measured).
    pub fn predicted_3000() -> Self {
        Self::new(
            "predicted, 3,000 context",
            vec![(1, 36.4), (2, 41.0), (4, 41.5), (8, 46.5), (16, 70.0)],
        )
        .unwrap()
    }

    pub fn at(&self, width: usize) -> io::Result<f64> {
        let p = &self.points;
        if let Some(&(_, ms)) = p.iter().find(|q| q.0 == width) {
            return Ok(ms);
        }
        let upper = p
            .iter()
            .position(|q| q.0 > width)
            .ok_or_else(|| invalid("The cost table does not reach this width"))?;
        let ((w0, c0), (w1, c1)) = (p[upper - 1], p[upper]);
        Ok(c0 + (c1 - c0) * (width - w0) as f64 / (w1 - w0) as f64)
    }
}

/// A greedy dump as the dump files store it.
pub struct Dump {
    pub case: String,
    pub prompt: Vec<u32>,
    pub output: Vec<u32>,
}

impl Dump {
    /// Read the `case`, `prompt_ids` and `output_ids` fields of a dump's JSON.
    /// Only these fields are parsed; the others are ignored.
    pub fn parse(json: &str) -> io::Result<Self> {
        fn value_at<'a>(json: &'a str, key: &str) -> io::Result<&'a str> {
            let quoted = format!("\"{key}\"");
            let at = json
                .find(&quoted)
                .ok_or_else(|| invalid(&format!("No {key} in the dump")))?;
            let rest = json[at + quoted.len()..].trim_start();
            rest.strip_prefix(':')
                .map(str::trim_start)
                .ok_or_else(|| invalid("Expected a colon"))
        }
        fn ids(json: &str, key: &str) -> io::Result<Vec<u32>> {
            let rest = value_at(json, key)?
                .strip_prefix('[')
                .ok_or_else(|| invalid("Expected an array"))?;
            let body = &rest[..rest
                .find(']')
                .ok_or_else(|| invalid("Unterminated array"))?];
            body.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().map_err(|_| invalid("Bad token ID")))
                .collect()
        }
        let case = value_at(json, "case")?
            .strip_prefix('"')
            .and_then(|s| s.split('"').next())
            .ok_or_else(|| invalid("Expected a string case"))?
            .to_owned();
        Ok(Self {
            case,
            prompt: ids(json, "prompt_ids")?,
            output: ids(json, "output_ids")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replays a fixed list of proposals, one per pass, cut to the maximum.
    struct Scripted(Vec<Vec<u32>>, usize);
    impl Proposer for Scripted {
        fn observe(&mut self, _: &[u32]) {}
        fn propose(&mut self, max: usize, out: &mut Vec<u32>) {
            out.clear();
            if let Some(next) = self.0.get(self.1) {
                out.extend(next.iter().take(max));
            }
            self.1 += 1;
        }
    }

    #[test]
    fn a_scripted_replay_matches_the_count_by_hand() {
        // Greedy output 10..=19 (10 tokens). 10 comes from prefill; anchor 10.
        let output: Vec<u32> = (10..20).collect();
        let script = vec![
            vec![11, 12, 13], // all right: emits 11 12 13 14, anchor 14
            vec![15, 99, 17], // 15 right, 99 wrong: emits 15 16, anchor 16
            vec![],           // declined: emits 17, anchor 17
            vec![42],         // wrong at once: emits 18, anchor 18
            vec![19, 20, 21], // one remaining token: cut to width 1, emits 19
        ];
        let r = replay(&[1, 2], &output, &mut Scripted(script, 0), 4).unwrap();
        assert_eq!(r.passes, 5);
        assert_eq!(r.emitted, 9);
        assert_eq!(r.declined, 2); // the empty one and the cut-to-nothing last one
        assert_eq!(r.proposed, 3 + 3 + 0 + 1 + 0);
        assert_eq!(r.accepted, 3 + 1);
        assert_eq!(r.per_pass, vec![0, 3, 1, 0, 1]);
        assert_eq!(r.widths, vec![0, 2, 1, 0, 2]);
        let costs = Costs::new("test", vec![(1, 10.0), (2, 12.0), (4, 16.0)]).unwrap();
        // 2×10 + 1×12 + 2×16 = 64 ms for 9 tokens.
        assert!((r.tokens_per_second(&costs).unwrap() - 9000.0 / 64.0).abs() < 1e-9);
    }

    #[test]
    fn the_oracle_emits_n_per_pass_until_the_end() {
        let output: Vec<u32> = (0..12).collect();
        let r = replay(&[7], &output, &mut Oracle::new(&[7], &output), 4).unwrap();
        // 11 tokens after prefill: 4 + 4 + 3.
        assert_eq!((r.passes, r.emitted, r.accepted), (3, 11, 8));
        assert_eq!(r.per_pass, vec![0, 0, 0, 1, 2]);
        let r = replay(&[7], &output, &mut Oracle::new(&[7], &output), 1).unwrap();
        assert_eq!((r.passes, r.emitted, r.declined), (11, 11, 11));
    }

    #[test]
    fn a_proposer_that_exceeds_its_maximum_is_an_error() {
        struct Greedy;
        impl Proposer for Greedy {
            fn observe(&mut self, _: &[u32]) {}
            fn propose(&mut self, max: usize, out: &mut Vec<u32>) {
                out.clear();
                out.resize(max + 1, 0);
            }
        }
        assert!(replay(&[1], &[1, 2, 3], &mut Greedy, 2).is_err());
    }

    #[test]
    fn costs_interpolate_between_points_and_refuse_beyond_them() {
        let c = Costs::parse("x", "1:30, 2:34, 4:34.5, 8:39").unwrap();
        assert_eq!(c.at(1).unwrap(), 30.0);
        assert!((c.at(3).unwrap() - 34.25).abs() < 1e-12);
        assert!((c.at(6).unwrap() - 36.75).abs() < 1e-12);
        assert!(c.at(9).is_err());
        assert!(Costs::parse("x", "2:34").is_err());
    }

    #[test]
    fn a_dump_parses_its_ids() {
        let d = Dump::parse(
            r#"{"case": "q", "prompt_ids": [1, 2, 3], "output_ids": [4,5],
            "output_text": "x \"output_ids\": [9]"}"#,
        )
        .unwrap();
        assert_eq!(
            (d.case.as_str(), d.prompt, d.output),
            ("q", vec![1, 2, 3], vec![4, 5])
        );
    }
}
