//! Throw-away trial of the example block_beside on small made models.
#[path = "fixtures/draft/mod.rs"]
mod fixture;
#[path = "fixtures/small.rs"]
mod small;
#[path = "../examples/verify_pass/trees.rs"]
#[allow(dead_code)]
mod trees;
use lwie_qwen4_metal::draft::list::Span;
use lwie_qwen4_metal::draft::pack::round_bf16;
use lwie_qwen4_metal::draft::{Draft, Folder, Guesses, Request, Tuning, Vocabulary};
use lwie_qwen4_metal::embedding::Table;
use lwie_qwen4_metal::engine::{Engine, Placing, Session, Settings};
use lwie_qwen4_metal::metal::{Device, View, HARDWARE};
use lwie_qwen4_metal::output::parts::split;
use std::sync::{Mutex, MutexGuard, PoisonError};
use trees::{pass, Kind};
static TURN: Mutex<()> = Mutex::new(());
const WIDTH: usize = 2048;
const VOCABULARY: usize = 248_320;
const TARGETS: usize = 5;
const LONG: usize = 64;
/// Splitmix64 over a counter. `fixtures/draft/generate.py` repeats it.
struct Random(u64);

impl Random {
    /// The numbers of the part `part`, such as one tensor.
    fn new(part: u64) -> Self {
        Self(part << 40)
    }

    fn next(&mut self) -> u64 {
        self.0 += 1;
        let mut value = self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        value = (value ^ value >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ value >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ value >> 31
    }

    /// Even over -1 to 1.
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

struct Setup {
    device: Device,
    folder: Folder,
    embedding: View,
    head: View,
    captures: View,
    _files: fixture::Folder,
    /// The last field, so it ends after the memory of the others.
    _turn: MutexGuard<'static, ()>,
}

fn setup() -> Option<Setup> {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        eprintln!("skipped: the draft needs the matrix units of {HARDWARE}");
        return None;
    }
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let mut part = 0;
    let files = fixture::Folder::filled(&fixture::draft(1), |name, shape| {
        part += 1;
        let mut random = Random::new(part);
        let (middle, scale) = match (name, shape) {
            (name, _) if name.contains("codebook") => (0.0, 0.7),
            (_, [_]) => (1.0, 0.3),
            (_, [_, inputs]) => (0.0, (3.0 / *inputs as f32).sqrt()),
            _ => (0.5, 0.3),
        };
        Some((0..shape.iter().product::<u64>()).map(|_| round_bf16(middle + scale * random.value())).collect())
    });
    let blocks = |part: u64, bytes: usize, scales: &[usize], scale: u16| {
        let mut random = Random::new(part);
        let mut block: Vec<u8> = (0..VOCABULARY * WIDTH / 256 * bytes).map(|_| (random.next() >> 32) as u8).collect();
        for block in block.chunks_exact_mut(bytes) {
            for at in scales {
                block[*at..at + 2].copy_from_slice(&scale.to_le_bytes());
            }
        }
        device.buffer_of(&block).unwrap().whole()
    };
    // F16 of about 0.002 and 0.0001.
    let (embedding, head) = (blocks(101, 176, &[0, 2], 0x1019), blocks(102, 210, &[208], 0x068E));
    // SAFETY: no command uses the head yet.
    split(unsafe { head.bytes_mut() }, WIDTH, 4).unwrap();
    let mut random = Random::new(103);
    let captures: Vec<f32> = (0..LONG * TARGETS * WIDTH).map(|_| random.value()).collect();
    let captures = device.buffer_of(&captures).unwrap().whole();
    Some(Setup { folder: Folder::open(&files.0).unwrap(), device, embedding, head, captures, _files: files, _turn: turn })
}

impl Setup {
    fn load(&self, tuning: Tuning) -> Draft {
        Draft::load(&self.device, &self.folder, &Table::Resident(self.embedding.clone()), &self.head, tuning).unwrap()
    }

}
fn keep(engine: &Engine, session: &mut Session, kept: &[usize]) {
    let mut command = engine.device().command().unwrap();
    unsafe { engine.keep(&mut command, session, kept).unwrap() };
    command.commit().wait().unwrap();
}
fn verify(engine: &mut Engine, session: &mut Session, own: &trees::Pass) -> (usize, String) {
    let s = engine.verify(session, &own.tokens, &own.parents).unwrap();
    (s.reads as usize, format!("{:?}", s.best))
}
fn same(a: &Guesses, b: &Guesses) -> bool { a.ids == b.ids && a.scores == b.scores }
#[test]
fn the_stand_in_leaves_the_draft_and_the_text() {
    let setup = setup().expect("matrix units");
    let mut draft = setup.load(Tuning::default());
    let text: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 4096).collect();
    let small = small::Small::new(&text);
    let mut settings = Settings::default();
    settings.experts.scratches = 2 * small::BLOCKS;
    let mut engine = small::engine(&setup.device, &small, settings);
    let blocks = engine.attention_blocks();
    println!("attention blocks {blocks:?}");
    let best: Vec<Vec<u32>> = text.iter().map(|t| (1..9).map(|k| (t + k * 13) % 4096).collect()).collect();
    let placings = [None, Some(Placing::Before), Some(Placing::After), Some(Placing::Spread { from: 0, stride: 1 }),
        Some(Placing::Spread { from: 4, stride: 1 }), Some(Placing::Spread { from: 4, stride: 4 })];
    for (rows, listed) in [(1, true), (2, false), (3, true), (5, true), (5, false)] {
        let (mut session, mut spare) = (engine.session().unwrap(), engine.session().unwrap());
        for at in 0..6 { let own = pass(Kind::Tree, &text, &best, at, 1); verify(&mut engine, &mut session, &own); keep(&engine, &mut session, &[0]); }
        let mut timed = 0;
        for index in 0..4 {
            let own = pass(Kind::Tree, &text, &best, session.tokens() as usize, rows);
            verify(&mut engine, &mut session, &own); keep(&engine, &mut session, &[]);
            let (reads, right) = verify(&mut engine, &mut session, &own);
            println!("rows {rows} pass {index} reads {reads}");
            if reads == 0 {
                timed += 1;
                let known = session.tokens() as usize;
                unsafe { draft.prepare(&Request { token: 77, known, rows: &[0, 1, 2], temperature: 0.8, cut: 0.9 }).unwrap() };
                let span: Span = if listed {
                    draft.list().go_on(&text[..=known], None);
                    draft.list().offer([40_000, 50_000, 60_001]);
                    let span = draft.list().span();
                    unsafe { draft.prepare_list() };
                    span
                } else { Vocabulary::Whole.into() };
                println!("  {span:?}");
                let mut first: Option<Guesses> = None;
                for placing in placings {
                    let levels = draft.dispatches(&setup.captures, 3, span);
                    let block = placing.map(|_| blocks[index % blocks.len()]);
                    let time = engine.beside(&session, &mut spare, block, &levels, placing.unwrap_or(Placing::Before)).unwrap();
                    drop(levels);
                    let found = unsafe { draft.guesses().unwrap() };
                    println!("  {placing:?} {} dispatches {} barriers", time.dispatches, time.barriers);
                    match &first { None => first = Some(found), Some(first) => assert!(same(first, &found), "{placing:?}") }
                }
                let time = engine.beside(&session, &mut spare, Some(blocks[0]), &[], Placing::Before).unwrap();
                println!("  block alone {} dispatches {} barriers", time.dispatches, time.barriers);
                keep(&engine, &mut session, &[]);
                assert_eq!(verify(&mut engine, &mut session, &own).1, right);
            }
            keep(&engine, &mut session, &own.kept);
        }
        assert!(timed > 0);
    }
}
