//! Two independent sequences, one resident model and a full prompt replay after reset.
use lwie::{
    attention_dispatch::{AttentionPath, ChunkedReader, KvSharing, MatrixReader, PrefillAttention},
    bpe::ByteBpe,
    chat::Specials,
    gguf,
    native_model::NativeModel,
    qwen35::{ends_generation, VOCABULARY},
    sample::Params,
};
use std::{env, error::Error, fs, io::BufReader, time::Instant};

fn input(path: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    Ok(fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse::<u32>)
        .collect::<Result<_, _>>()?)
}

fn sampling(params: Option<Params>) -> String {
    let Some(p) = params else {
        return "null".into();
    };
    format!(
        concat!(
            r#"{{"temperature":{},"top_k":{},"top_p":{},"min_p":{},"presence_penalty":{},"#,
            r#""frequency_penalty":{},"repeat_penalty":{},"penalty_last_n":{},"seed":{}}}"#
        ),
        p.temperature,
        p.top_k,
        p.top_p,
        p.min_p,
        p.presence_penalty,
        p.frequency_penalty,
        p.repeat_penalty,
        p.penalty_last_n,
        p.seed
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, path, capacity, a, b, limit, mode] = args.as_slice() else {
        return Err("Supply GGUF CAPACITY PATH1 PATH2 OUTPUT_TOKENS greedy|recommended".into());
    };
    let params = match mode.as_str() {
        "greedy" => None,
        "recommended" => Some(Params::recommended(20261219)),
        _ => return Err("Choose greedy or recommended".into()),
    };
    let capacity: usize = capacity.parse()?;
    let limit: usize = limit.parse()?;
    let prompts = [input(a)?, input(b)?];
    let lengths = prompts.each_ref().map(Vec::len);
    if prompts
        .iter()
        .flatten()
        .any(|&id| u64::from(id) >= VOCABULARY)
    {
        return Err("Supply Qwen3.5 vocabulary IDs".into());
    }
    if limit == 0
        || lengths
            .iter()
            .any(|&n| n == 0 || n.saturating_add(limit - 1) > capacity)
    {
        return Err("Fit two nonempty prompts and a positive output budget in the context".into());
    }

    let setup = Instant::now();
    let mut reader = BufReader::new(fs::File::open(path)?);
    let len = reader.get_ref().metadata()?.len();
    let data = gguf::read_tokenizer(&mut reader, len)?;
    let _specials = Specials::from_gguf(&data);
    let bpe = ByteBpe::from_gguf(data)?;
    let eos = bpe.eos();
    let mut model = NativeModel::load_sequences(reader, len, capacity, 2)?;
    model.enable_speculation()?;
    model.set_prefill_width(0)?;
    model.set_fp16_prefill(true)?;
    model.set_sampling(params)?;
    model.set_chunked_reader(ChunkedReader::Auto);
    model.set_attention_path(AttentionPath::Chunked)?;
    model.set_kv_sharing(KvSharing::auto())?;
    model.set_matrix_reader(MatrixReader::auto())?;
    model.set_prefill_attention(PrefillAttention::auto());
    let setup_ns = setup.elapsed().as_nanos().to_string();
    let ready_bytes = model.metal_allocated_bytes();
    let options = model.pair_options();
    // The compute library allocates the shared blocked-prefill scratch at 17 IDs.
    let blocked = lengths.iter().any(|&n| n >= 17);

    for visit in ["first", "reset"] {
        let mut ids = [Vec::with_capacity(limit), Vec::with_capacity(limit)];
        let mut first = [0; 2];
        let mut live = Vec::with_capacity(2);
        let before = model.pair_optimization_counts();
        let start = Instant::now();
        let reset_ns = if visit == "reset" {
            for s in 0..2 {
                model.reset_sequence(s)?;
            }
            start.elapsed().as_nanos()
        } else {
            0
        };
        for s in 0..2 {
            model.select(s)?;
            ids[s].push(model.greedy(&prompts[s])?);
            first[s] = start.elapsed().as_nanos();
        }
        let mut last = first;
        for _ in 1..limit {
            live.clear();
            for (s, lane) in ids.iter().enumerate() {
                let id = *lane.last().unwrap();
                if !ends_generation(id, eos) {
                    live.push((s, id));
                }
            }
            if live.is_empty() {
                break;
            }
            let next = model.step_sequences(&live)?;
            let now = start.elapsed().as_nanos();
            assert_eq!(next.len(), live.len());
            for (&(s, _), id) in live.iter().zip(next) {
                ids[s].push(id);
                last[s] = now;
            }
        }
        // Joint decoding starts when both first IDs are available.
        let total_ns = last[0].max(last[1]);
        let after = model.pair_optimization_counts();
        let outputs = ids.each_ref().map(Vec::len);
        let paired_steps = outputs[0].min(outputs[1]) - 1;
        let restores = after.0 - before.0;
        let saves = after.1 - before.1;
        let filtered = after.2 - before.2;
        assert_eq!(
            restores + saves,
            if options.first_projection_cache && blocked {
                paired_steps
            } else {
                0
            },
            "{visit} paired cache passes"
        );
        assert_eq!(
            filtered,
            if options.five_bit_vocabulary && params.is_some() {
                paired_steps
            } else {
                0
            },
            "{visit} paired vocabulary passes"
        );
        for s in 0..2 {
            assert_eq!(model.position_of(s), Some(lengths[s] + outputs[s] - 1));
        }
        println!(
            concat!(
                r#"{{"visit":"{}","context":{},"input_tokens":{:?},"output_limit":{},"output_tokens":{:?},"#,
                r#""mode":"{}","sampling":{},"eos":{},"prefill":"fp16","prefill_width":0,"prefill_attention":"auto","#,
                r#""attention":"chunked","attention_matrix":"auto","chunked_reader":"auto","kv_sharing":"auto","#,
                r#""first_projection_cache":{},"five_bit_vocabulary":{},"paired_steps":{},"#,
                r#""setup_ns":{},"reset_ns":{},"first_token_ns":{:?},"last_token_ns":{:?},"#,
                r#""first_ns":{},"decode_ns":{},"total_ns":{},"ready_metal_bytes":{},"metal_bytes":{},"#,
                r#""cache_restores":{},"cache_saves":{},"filtered_passes":{},"ids":{:?}}}"#
            ),
            visit,
            model.capacity(),
            lengths,
            limit,
            outputs,
            mode,
            sampling(model.sampling()),
            eos,
            options.first_projection_cache,
            options.five_bit_vocabulary,
            paired_steps,
            if visit == "first" {
                setup_ns.as_str()
            } else {
                "null"
            },
            reset_ns,
            first,
            last,
            first[1],
            total_ns - first[1],
            total_ns,
            ready_bytes,
            model.metal_allocated_bytes(),
            restores,
            saves,
            filtered,
            ids
        );
    }
    Ok(())
}
