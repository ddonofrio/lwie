//! The rows of the passes that the program times. They need no draft.

/// Tokens of the text that a pass of a tree keeps, about as many as a cycle of
/// Splash gives with the launch's sampling (issue #54).
pub const KEPT: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The next tokens of the text, and beside them tokens that the model found
    /// likely and the text does not have. The others would be refused guesses.
    Tree,
    /// Copies of one token, which use the experts of one row.
    Copies,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Copies => "copies",
        }
    }

    /// Tokens of the text that a pass of `rows` rows adds.
    pub fn kept(self, rows: usize) -> usize {
        match self {
            Self::Tree => rows.min(KEPT),
            Self::Copies => 1,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Pass {
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    pub kept: Vec<usize>,
}

/// The pass that reads token `at` of the text next. `best` holds for each token of
/// the text the most likely ones to follow it, the best first.
pub fn pass(kind: Kind, text: &[u32], best: &[Vec<u32>], at: usize, rows: usize) -> Pass {
    if kind == Kind::Copies {
        return Pass {
            tokens: vec![text[at]; rows],
            parents: vec![None; rows],
            kept: vec![0],
        };
    }
    let kept = kind.kept(rows);
    let mut tokens = text[at..at + kept].to_vec();
    let mut parents: Vec<_> = (0..kept).map(|row| row.checked_sub(1)).collect();
    for wrong in 0..rows - kept {
        let parent = wrong % kept;
        let next = text.get(at + parent + 1);
        let other = best[at + parent]
            .iter()
            .filter(|&token| Some(token) != next)
            .nth(wrong / kept);
        tokens.push(*other.expect("a pass has fewer rows than a token has candidates"));
        parents.push(Some(parent));
    }
    Pass {
        tokens,
        parents,
        kept: (0..kept).collect(),
    }
}

/// `a` and `b` of the line `a + b * x` closest to the points, and its largest error.
pub fn line(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let count = points.len() as f64;
    let mean = |part: fn(&(f64, f64)) -> f64| points.iter().map(part).sum::<f64>() / count;
    let (x, y) = (mean(|point| point.0), mean(|point| point.1));
    let shared: f64 = points
        .iter()
        .map(|point| (point.0 - x) * (point.1 - y))
        .sum();
    let spread: f64 = points.iter().map(|point| (point.0 - x).powi(2)).sum();
    let slope = shared / spread;
    let start = y - slope * x;
    let worst = points
        .iter()
        .map(|point| (point.1 - start - slope * point.0).abs())
        .fold(0.0, f64::max);
    (start, slope, worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_guesses_stand_beside_the_text() {
        let text = [10, 11, 12, 13];
        let best = vec![
            vec![11, 90, 91],
            vec![80, 12, 81],
            vec![70, 71, 13],
            vec![60, 61, 62],
        ];
        let found = pass(Kind::Tree, &text, &best, 0, 8);
        assert_eq!(found.tokens, [10, 11, 12, 90, 80, 70, 91, 81]);
        assert_eq!(
            found.parents,
            [
                None,
                Some(0),
                Some(1),
                Some(0),
                Some(1),
                Some(2),
                Some(0),
                Some(1)
            ]
        );
        assert_eq!(found.kept, [0, 1, 2]);
        assert_eq!(
            pass(Kind::Tree, &text, &best, 1, 2),
            Pass {
                tokens: vec![11, 12],
                parents: vec![None, Some(0)],
                kept: vec![0, 1]
            }
        );
        assert_eq!(
            pass(Kind::Copies, &text, &best, 2, 2),
            Pass {
                tokens: vec![12, 12],
                parents: vec![None; 2],
                kept: vec![0]
            }
        );
    }

    #[test]
    fn a_line_goes_through_its_points() {
        let (start, slope, worst) = line(&[(1.0, 5.0), (2.0, 7.0), (4.0, 11.0)]);
        assert!((start - 3.0).abs() < 1e-12 && (slope - 2.0).abs() < 1e-12 && worst < 1e-12);
    }
}
