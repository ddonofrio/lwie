//! Short prompts: how many guesses at absent experts are right, on recorded routes, and what a
//! simple model of the SSD makes of them. Counts are exact, times are a model.
//! rustc --edition 2021 -O count-short.rs && ./count-short FOLDER/issue-48
const KEYS: usize = 10240;
const READ: f64 = 0.294; // ms an expert, 120.5 ms / 409
struct Text { name: String, prompt: usize, tokens: usize, e: Vec<u16>, ids: Vec<u16>, prose: bool }
impl Text {
    fn key(&self, t: usize, b: usize, i: usize) -> usize { b * 256 + self.e[(t * 40 + b) * 8 + i] as usize }
}
/// What the session has used: the last use and a count that halves every 256 tokens.
#[derive(Clone)] struct Past { last: Vec<u64>, count: Vec<f64>, at: Vec<f64>, clock: f64, step: u64 }
impl Past {
    fn new() -> Self { Past { last: (0..KEYS).map(|k| (KEYS - k % 256 * 40 - k / 256) as u64).collect(), count: vec![0.0; KEYS], at: vec![0.0; KEYS], clock: 0.0, step: 1 << 20 } }
    fn run(&mut self, t: &Text, r: std::ops::Range<usize>) {
        for a in r { self.clock += 1.0; for b in 0..40 { self.step += 1; for i in 0..8 {
            let k = t.key(a, b, i); self.last[k] = self.step;
            self.count[k] = self.count[k] * (-(self.clock - self.at[k]) / 256.0).exp2() + 1.0; self.at[k] = self.clock;
        } } }
    }
    /// Least recently used leaves; its content is always the `slots` latest keys.
    fn held(&self, slots: usize) -> Vec<bool> {
        let mut k: Vec<usize> = (0..KEYS).collect(); k.sort_by_key(|&k| std::cmp::Reverse(self.last[k]));
        let mut h = vec![false; KEYS]; k[..slots].iter().for_each(|&k| h[k] = true); h
    }
    /// Uses a token, by the halving count.
    fn rate(&self, k: usize) -> f64 { self.count[k] * (-(self.clock - self.at[k]) / 256.0).exp2() * std::f64::consts::LN_2 / 256.0 }
}
/// `ahead` blocks may be guessed at, `room` guesses wait at most, `unit` start together, and
/// none under the chance `least`. Gives ms, guesses read, right ones, ms that blocks waited for guesses.
fn pass(needs: &[Vec<usize>], absent: &[Vec<(usize, f64)>], mix: f64, rest: f64, ahead: usize, room: usize, unit: usize, least: f64) -> [f64; 4] {
    let (mut now, mut ssd, mut read, mut right, mut late) = (0.0f64, 0.0f64, 0usize, 0usize, 0.0f64);
    let mut have = vec![vec![]; 40]; let mut next = vec![0usize; 40];
    for b in 0..40 {
        // The mixers and the router run: the SSD takes guesses until they end.
        let ends = now + mix;
        if ssd < now { ssd = now }
        while ahead > 0 && ssd < ends {
            let waiting: usize = have[b + 1..].iter().map(Vec::len).sum();
            let mut n = 0;
            while n < unit && waiting + n < room {
                let best = (b + 1..40.min(b + 1 + ahead)).filter_map(|c| absent[c].get(next[c]).map(|x| (c, x.0, x.1)))
                    .filter(|x| x.2 >= least).max_by(|x, y| x.2.total_cmp(&y.2).then(y.0.cmp(&x.0)));
                let Some((c, k, _)) = best else { break };
                next[c] += 1; have[c].push(k); n += 1;
            }
            if n == 0 { break }
            read += n; ssd += n as f64 * READ;
        }
        let missing = needs[b].iter().filter(|k| !have[b].contains(k)).count();
        right += needs[b].len() - missing;
        if missing > 0 { late += (ssd - ends).max(0.0); ssd = ssd.max(ends) + missing as f64 * READ; now = ssd.max(ends + rest) } else { now = ends + rest }
    }
    [now, read as f64, right as f64, late]
}
fn main() {
    let dir = std::env::args().nth(1).unwrap(); let mut texts = vec![];
    for (f, names, prompts) in [("long/code-1", vec!["code-1"], vec![125]), ("long/prose-1", vec!["prose-1"], vec![90]), ("long/code-2", vec!["code-2"], vec![120]), ("long/prose-2", vec!["prose-2"], vec![103]), ("texts-l", vec!["short-code-1", "short-code-2", "short-prose-1", "short-prose-2"], vec![49, 38, 42, 43])] {
        let words = |n: &str| std::fs::read(format!("{dir}/{f}/{n}")).unwrap().chunks(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect::<Vec<_>>();
        let (e, ids) = (words("experts.u16"), words("next-experts.u16")); let mut at = 0;
        for ((line, n), p) in std::fs::read_to_string(format!("{dir}/{f}/sequences.txt")).unwrap().lines().zip(names).zip(prompts) {
            let n_tokens = line.split_whitespace().count(); let r = at..at + n_tokens; at = r.end;
            texts.push(Text { name: n.into(), prompt: p, tokens: n_tokens, e: e[r.start * 320..r.end * 320].to_vec(), ids: ids[r.start * 624..r.end * 624].to_vec(), prose: n.contains("prose") });
        }
        assert!(at * 320 == e.len() && at * 624 == ids.len());
    }
    // The saved uses of a reply: the chance that 256 tokens use an expert.
    let chances: Vec<Vec<f64>> = texts.iter().map(|t| { let mut c = vec![0.0; KEYS]; for a in t.prompt..t.tokens { for b in 0..40 { for i in 0..8 { c[t.key(a, b, i)] += 1.0 } } }
        c.iter().map(|x: &f64| x / (t.tokens - t.prompt) as f64).collect() }).collect();
    let whole = |p: &mut Past, i: usize| p.run(&texts[i], 0..texts[i].tokens);
    println!("store\trows\tslots\trule\tahead\troom\tunit\tleast\tcases\tabsent\tneeded\tread\tright\tright %\tms before\tms\tgain %\tlate ms\tcases that lose");
    for case in ["other", "same", "own"] { for slots in [8866usize, 8292] {
        // The four long texts are the targets.
        let mut places = vec![];
        for t in 0..4 {
            let same = (0..4).find(|&i| i != t && texts[i].prose == texts[t].prose).unwrap(); let other = (0..4).find(|&i| texts[i].prose != texts[t].prose).unwrap();
            let mut p = Past::new();
            match case { "other" => { whole(&mut p, same); whole(&mut p, other) } "same" => { whole(&mut p, other); whole(&mut p, same) } _ => { whole(&mut p, same); whole(&mut p, other) } }
            let mut done = 0; let mut s = 512;
            while s + 1024 <= texts[t].tokens {
                if case == "own" { p.run(&texts[t], done..s); done = s; }
                places.push((t, if case == "own" { s + 512 } else { s }, p.clone())); s += 1024;
            }
        }
        for rows in [8usize, 24, 64, 128, 256] {
            // Without the resident experts, which run beside the reads. Only 24 and 64 rows were timed.
            let mix = match rows { 8 => 0.8, 24 => 1.08, 64 => 1.30, 128 => 1.7, _ => 2.4 }; let rest = 0.35;
            let mut lists = vec![];
            for (t, s, p) in &places {
                let held = p.held(slots); let x = &texts[*t];
                let mut used = vec![0u32; KEYS]; for a in *s..s + rows { for b in 0..40 { for i in 0..8 { used[x.key(a, b, i)] += 1 } } }
                let needs: Vec<Vec<usize>> = (0..40).map(|b| (b * 256..b * 256 + 256).filter(|&k| used[k] > 0 && !held[k]).collect()).collect();
                let near: Vec<f64> = { let mut v = vec![0.0; KEYS]; for a in *s..s + rows { for b in 1..40 { let q = (a * 39 + b - 1) * 16; for id in &x.ids[q..q + 8] { v[b * 256 + *id as usize] += 1.0 } } } v };
                let mut rules = vec![];
                for rule in ["number", "saved", "session", "both", "latest", "next router"] {
                    let absent: Vec<Vec<(usize, f64)>> = (0..40).map(|b| {
                        let mut v: Vec<(usize, f64)> = (b * 256..b * 256 + 256).filter(|&k| !held[k]).map(|k| {
                            let saved: f64 = (0..8).filter(|i| i != t).map(|i| 1.0 - (-chances[i][k] * rows as f64).exp()).sum::<f64>() / 7.0;
                            let mine = 1.0 - (-p.rate(k) * rows as f64).exp();
                            (k, match rule { "number" => 0.5, "saved" => saved, "session" => mine, "both" => 0.5 * (saved + mine), "latest" => p.last[k] as f64 / p.step as f64, _ => near[k] })
                        }).filter(|x| rule != "next router" || x.1 > 0.0).collect();
                        v.sort_by(|a, b| b.1.total_cmp(&a.1)); v }).collect();
                    rules.push((rule, absent));
                }
                lists.push((needs, rules));
            }
            let n = lists.len() as f64;
            for r in 0..6 {
                let forms: Vec<(usize, usize, usize, f64)> = match r { 1 | 3 => vec![(1, 64, 1, 0.0), (4, 64, 1, 0.0), (8, 64, 1, 0.0), (39, 64, 1, 0.0), (39, 256, 1, 0.0), (8, 64, 4, 0.0), (8, 64, 8, 0.0), (8, 64, 1, 0.2), (39, 64, 1, 0.3), (39, 256, 1, 0.3)], 5 => vec![(1, 64, 1, 0.0)], _ => vec![(8, 64, 1, 0.0)] };
                for (ahead, room, unit, least) in forms {
                    let (mut sum, mut before, mut lose, mut count) = ([0.0; 4], 0.0, 0, [0.0; 2]);
                    for (needs, rules) in &lists {
                        let base = pass(needs, &rules[r].1, mix, rest, 0, room, unit, least)[0]; let now = pass(needs, &rules[r].1, mix, rest, ahead, room, unit, least);
                        before += base; lose += usize::from(now[0] > base); for i in 0..4 { sum[i] += now[i] }
                        count[0] += rules[1].1.iter().map(Vec::len).sum::<usize>() as f64; count[1] += needs.iter().map(Vec::len).sum::<usize>() as f64;
                    }
                    println!("{case}\t{rows}\t{slots}\t{}\t{ahead}\t{room}\t{unit}\t{least}\t{n}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.0}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{lose}", lists[0].1[r].0, count[0] / n, count[1] / n, sum[1] / n, sum[2] / n, 100.0 * sum[2] / sum[1].max(1.0), before / n, sum[0] / n, 100.0 * (1.0 - sum[0] / before), sum[3] / n);
                }
            }
        }
    } }
    for t in &texts { eprintln!("{} {} {}", t.name, t.prompt, t.tokens) }
}
