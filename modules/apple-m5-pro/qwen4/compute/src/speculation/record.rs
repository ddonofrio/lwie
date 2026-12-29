//! When the device and the host worked in each cycle of a reply.
//!
//! The host is always in one part of the cycle, so its spans follow each other
//! without a gap. Where the device has no command, they tell why.

/// Seconds on the clock of the device's commands, from the start to the end.
pub type Span = (f64, f64);

/// What the host does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Doing {
    /// Encodes the commit of the kept rows and the draft.
    Commit,
    /// Learns from the cycle before.
    Learn,
    /// The caller has the tokens.
    Caller,
    AwaitDraft,
    /// Reads the guesses and chooses the rows.
    Tree,
    /// A pass that ran in vain, because an expert came too late.
    Lost,
    Encode,
    /// Has encoded, and waits for the n-gram rows.
    Fetch,
    /// Waits for the pass, and serves the experts that it misses.
    AwaitPass,
    /// Tests the guesses and draws the next token.
    Test,
}

impl Doing {
    pub fn name(self) -> &'static str {
        match self {
            Self::Commit => "commit",
            Self::Learn => "learn",
            Self::Caller => "caller",
            Self::AwaitDraft => "await draft",
            Self::Tree => "tree",
            Self::Lost => "lost",
            Self::Encode => "encode",
            Self::Fetch => "fetch",
            Self::AwaitPass => "await pass",
            Self::Test => "test",
        }
    }
}

/// A cycle, from the commit of the rows of the one before to that of its own.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cycle {
    pub span: Span,
    /// The rows of the pass. `parents` is as `Tree::parents`.
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    pub kept: Vec<usize>,
    /// Experts read, and the blocks that waited for them.
    pub missing: usize,
    pub waits: usize,
    /// The pass ran a second time. `pass` and `served` hold that one, and the time of
    /// the first is only in the host's `Doing::Lost`.
    pub lost: bool,
    pub draft: Vec<Span>,
    pub pass: Vec<Span>,
    /// The host's work for each of those blocks.
    pub served: Vec<Span>,
    /// Seconds of the n-gram fetch, which runs beside the encoding.
    pub fetch: f64,
    pub host: Vec<(Doing, Span)>,
}

/// Collects the cycles of a reply.
#[derive(Debug, Default)]
pub struct Recorder {
    ended: Vec<Cycle>,
    running: Option<Cycle>,
    /// The end of the host's last span.
    since: f64,
}

impl Recorder {
    /// Ends the cycle, if one runs. `kept` are the rows of its pass that stay.
    pub fn end(&mut self, kept: &[usize], at: f64) {
        self.mark(Doing::Test, at);
        if let Some(mut cycle) = self.running.take() {
            cycle.span.1 = at;
            cycle.kept = kept.to_vec();
            self.ended.push(cycle);
        }
    }

    /// Starts a cycle where the last one ended.
    pub fn start(&mut self, at: f64) {
        self.since = at;
        self.running = Some(Cycle {
            span: (at, at),
            ..Cycle::default()
        });
    }

    /// The host did this since the last mark. An earlier time adds nothing.
    pub fn mark(&mut self, doing: Doing, at: f64) {
        let Some(cycle) = &mut self.running else {
            return;
        };
        if at > self.since {
            cycle.host.push((doing, (self.since, at)));
            self.since = at;
        }
    }

    pub fn running(&mut self) -> Option<&mut Cycle> {
        self.running.as_mut()
    }

    /// The cycles that ended.
    pub fn cycles(self) -> Vec<Cycle> {
        self.ended
    }
}
