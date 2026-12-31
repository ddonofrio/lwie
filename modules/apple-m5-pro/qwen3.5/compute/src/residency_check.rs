//! Device checks of the memory that a session keeps resident between requests.
use super::{mtp::{prefill_with_head_as, stream_mtp, CatchUp, MtpHead, PrefillHead}, prompt_space_check::load, *};
use std::{collections::BTreeMap, env, time::{Duration, Instant}};

/// A loaded model and its head, prepared as a server does. `seconds` is how long the memory
/// stays after a request, and without it the session keeps only its weights.
fn prepare(context: usize, seconds: Option<&str>) -> (NativeModel, MtpHead, Vec<u32>) {
    let (mut model, ids) = load(context);
    let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF")).unwrap();
    head.set_variants(&[crate::mtp::DraftVocab::Context(16_384)]).unwrap();
    if let Some(seconds) = seconds {
        env::set_var("LWIE_KEEP_RESIDENT_SECONDS", seconds);
        assert!(head.keep_ready(&mut model).unwrap());
        env::remove_var("LWIE_KEEP_RESIDENT_SECONDS");
    }
    (model, head, ids)
}

/// Milliseconds to the first token of a prompt and from there to the next one, and both tokens.
fn request(model: &mut NativeModel, head: &mut MtpHead, ids: &[u32]) -> ([f64; 2], [u32; 2]) {
    let begin = Instant::now();
    model.arrive();
    model.reset().unwrap();
    let first = prefill_with_head_as(model, head, ids, PrefillHead::Auto).unwrap();
    let prompt = begin.elapsed().as_secs_f64() * 1e3;
    let (mut next, mut both) = (0, 0.0);
    stream_mtp(model, head, ids, first, 64, CatchUp::Lazy, |id| {
        (next, both) = (id, begin.elapsed().as_secs_f64() * 1e3);
        Ok(false)
    }).unwrap();
    ([prompt, both - prompt], [first, next])
}

/// A model unloads at any moment of a beat, and the next one loads and answers.
#[test]
#[ignore = "loads OmniCoder many times; requires exclusive machine access"]
fn a_model_unloads_during_a_beat() {
    let loads: u64 = env::var("LWIE_UNLOADS").map_or(100, |n| n.parse().unwrap());
    let mut expected = None;
    for visit in 0..loads {
        let (mut model, mut head, ids) = prepare(16_384, Some("600"));
        let (_, tokens) = request(&mut model, &mut head, &ids[..40]);
        assert_eq!(*expected.get_or_insert(tokens), tokens);
        // The thread asks up to 500 ms after the last command.
        std::thread::sleep(Duration::from_millis(visit * 37 % 700));
        let begin = Instant::now();
        // As the plugin drops them: the model first.
        drop(model);
        drop(head);
        println!("UNLOAD visit={visit} ms={:.1}", begin.elapsed().as_secs_f64() * 1e3);
    }
}

/// Milliseconds of a request by the pause before it: with only the weights in a residency set
/// (`main`), with the rest too but no beat (`ready`), and as served (`beat`), in a new load for
/// every visit. `LWIE_IDLE_TOKENS`, `LWIE_IDLE_SECONDS`, `LWIE_IDLE_ARMS`, `LWIE_IDLE_VISITS`
/// and `LWIE_IDLE_CONTEXT` replace the defaults. The first visit warms the file cache.
#[test]
#[ignore = "loads OmniCoder many times; requires exclusive machine access"]
fn idle_request_measure() {
    let list = |name, or: &str| -> Vec<String> {
        env::var(name).unwrap_or_else(|_| or.into()).split(',').map(str::to_owned).collect()
    };
    let arms = list("LWIE_IDLE_ARMS", "main,ready,beat");
    let visits: usize = list("LWIE_IDLE_VISITS", "3")[0].parse().unwrap();
    let context = list("LWIE_IDLE_CONTEXT", "131072")[0].parse().unwrap();
    let pauses: Vec<f64> = list("LWIE_IDLE_SECONDS", "10,60").iter().map(|s| s.parse().unwrap()).collect();
    for n in list("LWIE_IDLE_TOKENS", "2000,10000") {
        let n: usize = n.parse().unwrap();
        let mut times = BTreeMap::<(usize, String), [Vec<f64>; 2]>::new();
        let mut expected = None;
        for visit in 0..=visits {
            let mut order: Vec<usize> = (0..arms.len()).collect();
            if visit % 2 == 1 { order.reverse(); }
            for arm in order {
                let begin = Instant::now();
                let (mut model, mut head, ids) = prepare(context, match arms[arm].as_str() {
                    "main" => None,
                    "ready" => Some("0"),
                    "beat" => Some("600"),
                    name => panic!("no arm {name}"),
                });
                let load = begin.elapsed().as_secs_f64() * 1e3;
                let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
                // The first of the load, then one without a pause before each pause.
                let requests = [("first".to_owned(), 0.0)].into_iter()
                    .chain(pauses.iter().flat_map(|&s| [("next".to_owned(), 0.0), (format!("after-{s}s"), s)]));
                for (name, pause) in requests {
                    std::thread::sleep(Duration::from_secs_f64(pause));
                    let ([prompt, step], tokens) = request(&mut model, &mut head, &ids);
                    println!("IDLE_VISIT n={n} visit={visit} arm={} request={name} load_ms={load:.1} prompt_ms={prompt:.2} next_ms={step:.2} bytes={}",
                        arms[arm], model.metal_allocated_bytes());
                    assert_eq!(*expected.get_or_insert(tokens), tokens);
                    if visit > 0 {
                        let row = times.entry((arm, name)).or_default();
                        row[0].push(prompt);
                        row[1].push(step);
                    }
                }
            }
        }
        for ((arm, name), mut row) in times {
            for times in &mut row { times.sort_by(f64::total_cmp); }
            let of = |times: &[f64]| format!("{:.2} ({:.2} to {:.2})", times[times.len() / 2], times[0], times[times.len() - 1]);
            println!("IDLE n={n} arm={} request={name} prompt_ms={} next_ms={}", arms[arm], of(&row[0]), of(&row[1]));
        }
    }
}
