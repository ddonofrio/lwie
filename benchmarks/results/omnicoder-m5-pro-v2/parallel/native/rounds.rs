// Append to the fixed-depth verifier. Complete the rollback before the next
// lane uses the shared scratch. Each lane retains its own draft and budget.
pub struct Round {
    anchor: u32,
    left: usize,
    drafts: Vec<u32>,
    draft_ns: u64,
    pub steps: Vec<Step>,
}

impl Round {
    pub fn start(model: &mut NativeModel, head: &mut MtpHead, input: &[u32],
                 anchor: u32, left: usize) -> io::Result<Self> {
        let began = Instant::now();
        head.start_vocab(model, input)?;
        head.observe_vocab(model, &[anchor])?;
        let drafts = head.cycle_tail(
            model, None, model.position, &[], Hidden::Pass, anchor, left.min(4),
        )?;
        let draft_ns = began.elapsed().as_nanos() as u64;
        Ok(Self { anchor, left, drafts, draft_ns, steps: Vec::new() })
    }

    pub fn live(&self) -> bool {
        self.left > 0
    }

    pub fn advance(&mut self, model: &mut NativeModel, head: &mut MtpHead,
                   mut emit: impl FnMut(u32) -> io::Result<()>) -> io::Result<()> {
        let began = Instant::now();
        let k = self.drafts.len();
        if self.left == 0 || k != self.left.min(4) {
            return Err(io::Error::other("Expected four proposals or the remaining budget"));
        }
        let start = model.position;
        let mut pass = Vec::with_capacity(k + 1);
        pass.push(self.anchor);
        pass.extend_from_slice(&self.drafts);
        let outputs = model.run_pass(&pass)?;
        let verdict = agreement(&pass, &outputs)?;
        let accepted = verdict.keep - 1;
        model.position += verdict.keep;
        head.judge_vocab(k, verdict.keep, verdict.next);
        let mut issued = 0;
        for token in self.drafts[..accepted].iter().copied().chain([verdict.next]) {
            if self.left == 0 {
                break;
            }
            self.left -= 1;
            issued += 1;
            self.anchor = token;
            emit(token)?;
        }
        self.steps.push(Step {
            proposed: k,
            accepted,
            bonus: usize::from(issued > accepted && accepted == k),
            fallback: usize::from(issued > accepted && accepted < k),
            draft_ns: self.draft_ns,
            verify_ns: began.elapsed().as_nanos() as u64,
        });
        let tail = Instant::now();
        let replay = (verdict.keep < pass.len()).then_some((start, verdict.keep));
        if self.live() {
            head.observe_vocab(model, &outputs[..issued])?;
        }
        self.drafts = head.cycle_tail(
            model, replay, start, &pass[..verdict.keep], Hidden::Pass,
            self.anchor, self.left.min(4),
        )?;
        self.draft_ns = tail.elapsed().as_nanos() as u64;
        if !self.live() {
            self.steps.last_mut().unwrap().verify_ns += self.draft_ns;
        }
        Ok(())
    }
}
