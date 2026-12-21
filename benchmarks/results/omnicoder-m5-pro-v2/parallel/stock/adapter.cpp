// Reuse the stock benchmark adapter's clock, token and decode helpers.
#define main lwie_sequential_adapter_entry
#include LWIE_STOCK_ADAPTER_SOURCE
#undef main

#include <limits>
#include <utility>

namespace {

constexpr int draft_depth = 4;
using Rows = std::vector<std::pair<int, int>>;

struct Event {
    const char *phase;
    ns start;
    ns end;
    Rows rows;
};

struct Step {
    int proposed;
    int accepted = 0;
    int fallback = 0;
    int bonus = 0;
    ns draft_ns = 0;
    ns verify_ns = 0;
};

struct Request : Lane {
    ids history;
    ids proposals;
    ids pending;
    std::vector<Step> steps;
    ns prefill_start = 0;
    ns prefill_end = 0;
    ns delivery_end = 0;
};

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct ParallelHead {
    common_params_speculative config;
    std::unique_ptr<llama_context, decltype(&llama_free)> draft{nullptr, llama_free};
    std::unique_ptr<common_speculative, common_speculative_deleter> spec;
    uint32_t sequences;

    ParallelHead(llama_model *model, llama_context *target, llama_context_params cp)
        : sequences(llama_n_seq_max(target)) {
        check(llama_model_n_layer_nextn(model) == 1, "Expected the verified single nextn layer");
        check(llama_n_rs_seq(target) >= draft_depth, "Missing target rollback slots");
        cp.n_rs_seq = 0;
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target;
        draft.reset(llama_init_from_model(model, cp));
        check(draft && llama_n_ctx_seq(draft.get()) == llama_n_ctx_seq(target)
              && llama_n_seq_max(draft.get()) == sequences, "Draft sequence capacity");
        config.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        config.draft.n_max = draft_depth;
        config.draft.p_min = 0.0f;
        config.draft.ctx_tgt = target;
        config.draft.ctx_dft = draft.get();
        init();
    }

    void init() {
        spec.reset(common_speculative_init(config, sequences));
        check(spec && common_speculative_n_max(spec.get()) == draft_depth, "Stock MTP depth");
    }

    void reset() {
        spec.reset();
        llama_memory_clear(llama_get_memory(config.draft.ctx_tgt), true);
        llama_memory_clear(llama_get_memory(draft.get()), true);
        init();
    }

    void sync() const { llama_synchronize(draft.get()); }
};

Rows batch_rows(const common_batch &batch, size_t count) {
    std::vector<int> counts(count);
    for (const auto &token : batch.tokens) {
        check(token.seq_ids_extra.empty(), "Shared native batch token");
        ++counts.at(token.seq_id);
    }
    Rows rows;
    for (size_t i = 0; i < count; ++i) {
        if (counts[i] > 0) rows.emplace_back(int(i), counts[i]);
    }
    return rows;
}

void process(llama_context *ctx, common_batch &batch, ParallelHead *head) {
    decode(ctx, batch.get());
    if (head) check(common_speculative_process(head->spec.get(), batch), "Draft state update");
    llama_synchronize(ctx);
    if (head) head->sync();
}

void trim(llama_context *ctx, llama_seq_id seq, llama_pos pos) {
    auto mem = llama_get_memory(ctx);
    if (llama_memory_seq_pos_max(mem, seq) >= pos) {
        check(llama_memory_seq_rm(mem, seq, pos, -1), "Sequence rollback");
    }
}

void publish(Request &request, const llama_vocab *vocab, llama_token id, size_t budget) {
    const bool eog = llama_vocab_is_eog(vocab, id);
    char piece[8192];
    const int length = eog ? 0 : llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
    check(length >= 0, "Decoded piece size");
    request.generated.push_back(id);
    request.bytes.append(piece, size_t(length));
    request.times.push_back(now());
    request.stopped = eog || request.generated.size() == budget;
    if (request.stopped) request.delivery_end = now();
}

void prompt_batches(llama_context *ctx, ParallelHead *head, common_batch &batch,
                    std::vector<Request> &requests, std::vector<Event> &events) {
    const int size = int(requests.front().prompt.size());
    const int count = int(requests.size());
    const int width = int(llama_n_batch(ctx)) / count;
    check(width > 0, "Prompt batch capacity");
    for (int base = 0; base < size; base += width) {
        batch.clear();
        const int stop = std::min(size, base + width);
        for (int i = 0; i < count; ++i) {
            for (int pos = base; pos < stop; ++pos) {
                const bool logits = pos == size - 1;
                const int index = batch.add(requests[i].prompt[pos], pos, i, logits);
                if (logits) requests[i].logit = index;
            }
        }
        auto rows = batch_rows(batch, requests.size());
        const ns start = now();
        process(ctx, batch, head);
        const ns end = now();
        for (const auto &[seq, rows_in_seq] : rows) {
            check(rows_in_seq == stop - base, "Prompt row count");
            if (base == 0) requests[seq].prefill_start = start;
            requests[seq].prefill_end = end;
        }
        events.push_back({"prompt", start, end, std::move(rows)});
    }
}

void decode_step(llama_context *ctx, common_batch &batch, llama_sampler *sampler,
                 const llama_vocab *vocab, std::vector<Request> &requests,
                 const std::vector<int> &active, size_t budget, std::vector<Event> &events) {
    batch.clear();
    for (int i : active) {
        auto &request = requests[i];
        const auto pos = llama_pos(request.prompt.size() + request.generated.size() - 1);
        request.logit = batch.add(request.generated.back(), pos, i, true);
    }
    auto rows = batch_rows(batch, requests.size());
    const ns start = now();
    process(ctx, batch, nullptr);
    events.push_back({"decode", start, now(), std::move(rows)});
    for (int i : active) {
        auto &request = requests[i];
        publish(request, vocab, llama_sampler_sample(sampler, ctx, request.logit), budget);
    }
}

struct PendingDraft {
    int lane;
    int depth;
    int pos;
};

void mtp_step(llama_context *ctx, ParallelHead &head, common_batch &batch, llama_sampler *sampler,
              const llama_vocab *vocab, std::vector<Request> &requests,
              const std::vector<int> &active, size_t budget, std::vector<Event> &events) {
    auto *spec = head.spec.get();
    std::vector<PendingDraft> pending;
    pending.reserve(active.size());
    for (int i : active) {
        auto &request = requests[i];
        const int depth = std::min(draft_depth, int(budget - request.generated.size()));
        const int pos = int(request.history.size());
        check(pos + std::max(depth, draft_depth - 1) < int(llama_n_ctx_seq(ctx)),
              "Native draft or verification exceeds context");
        request.proposals.clear();
        request.pending.clear();
        auto &params = common_speculative_get_draft_params(spec, i);
        params = {true, depth, pos, request.generated.back(), &request.history, &request.proposals};
        pending.push_back({i, depth, pos});
    }

    const ns draft_start = now();
    common_speculative_draft(spec);
    head.sync();
    const ns draft_end = now();
    Rows proposed;
    proposed.reserve(active.size());
    for (const auto &draft : pending) {
        const auto &request = requests[draft.lane];
        check(int(request.proposals.size()) == draft.depth, "Stock MTP returned an unexpected depth");
        proposed.emplace_back(draft.lane, int(request.proposals.size()));
    }
    events.push_back({"draft", draft_start, draft_end, std::move(proposed)});

    const ns verify_start = now();
    batch.clear();
    // Keep each lane's rows contiguous for the stock hidden-state update.
    for (const auto &[lane, depth, pos] : pending) {
        auto &request = requests[lane];
        trim(head.draft.get(), lane, pos);
        request.logit = batch.add(request.generated.back(), pos, lane, true);
        for (int j = 0; j < depth; ++j) {
            batch.add(request.proposals[j], pos + j + 1, lane, true);
        }
    }
    auto rows = batch_rows(batch, requests.size());
    process(ctx, batch, &head);

    for (const auto &[lane, depth, pos] : pending) {
        auto &request = requests[lane];
        Step step{depth};
        step.draft_ns = draft_end - draft_start;
        for (int j = 0; j <= depth; ++j) {
            const llama_token id = llama_sampler_sample(sampler, ctx, request.logit + j);
            const bool match = j < depth && id == request.proposals[j];
            if (match) ++step.accepted;
            else if (j == depth) ++step.bonus;
            else ++step.fallback;
            request.history.push_back(j == 0 ? request.generated.back() : request.pending.back());
            request.pending.push_back(id);
            if (!match || llama_vocab_is_eog(vocab, id)
                || request.generated.size() + request.pending.size() == budget) break;
        }
        common_speculative_accept(spec, lane, uint16_t(step.accepted));
        const int committed = pos + int(request.pending.size());
        check(committed == int(request.history.size()), "Native sequence position");
        trim(ctx, lane, committed);
        trim(head.draft.get(), lane, committed);
        request.steps.push_back(step);
    }
    llama_synchronize(ctx);
    head.sync();
    const ns verify_end = now();
    events.push_back({"verify", verify_start, verify_end, std::move(rows)});
    for (int i : active) {
        auto &request = requests[i];
        request.steps.back().verify_ns = verify_end - verify_start;
        for (llama_token id : request.pending) publish(request, vocab, id, budget);
    }
}

json trace_json(const std::vector<Event> &events) {
    auto trace = json::array();
    for (const auto &event : events) {
        auto rows = json::array();
        for (const auto &[lane, count] : event.rows) rows.push_back(json::array({lane, count}));
        trace.push_back(json::array({event.phase, event.start, event.end, std::move(rows)}));
    }
    return trace;
}

void visit(const std::vector<ids> &prompts, size_t budget, json observed, const llama_vocab *vocab,
           llama_context *ctx, ParallelHead *head, bool reset, ns load_ns) {
    const int count = int(prompts.size());
    std::vector<Request> requests(count);
    std::vector<Event> events;
    auto sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
        llama_sampler_init_greedy(), llama_sampler_free);
    common_batch batch(ctx);
    for (int i = 0; i < count; ++i) {
        auto &request = requests[i];
        request.prompt = prompts[i];
        request.generated.reserve(budget);
        request.times.reserve(budget);
        request.bytes.reserve(8 * budget);
        if (head) {
            request.history = request.prompt;
            request.history.reserve(request.prompt.size() + budget);
            request.steps.reserve(budget);
            request.proposals.reserve(draft_depth);
            request.pending.reserve(draft_depth + 1);
        }
    }
    std::vector<int> active;
    active.reserve(count);
    ns reset_ns = 0;
    const ns start = now();
    if (reset) {
        if (head) head->reset();
        else llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        if (head) head->sync();
        const ns reset_end = now();
        reset_ns = reset_end - start;
        events.push_back({"reset", start, reset_end, {}});
    }
    prompt_batches(ctx, head, batch, requests, events);

    for (int i = 0; i < count; ++i) {
        auto &request = requests[i];
        request.occupied = llama_memory_seq_pos_max(llama_get_memory(ctx), i) + 1;
        check(request.occupied == int(request.prompt.size()), "Native prompt coverage");
        if (head) common_speculative_begin(head->spec.get(), i, request.history);
        publish(request, vocab, llama_sampler_sample(sampler.get(), ctx, request.logit), budget);
        if (!request.stopped) active.push_back(i);
    }
    while (!active.empty()) {
        if (head) mtp_step(ctx, *head, batch, sampler.get(), vocab, requests, active, budget, events);
        else decode_step(ctx, batch, sampler.get(), vocab, requests, active, budget, events);
        active.erase(std::remove_if(active.begin(), active.end(), [&](int i) {
            return requests[i].stopped;
        }), active.end());
    }
    const ns end = now();

    auto lanes = json::array();
    auto outputs = json::array();
    for (int i = 0; i < count; ++i) {
        const auto &request = requests[i];
        json lane = {{"request_id", "r" + std::to_string(i)}, {"arrival_ns", start},
            {"prefill_start_ns", request.prefill_start}, {"prefill_end_ns", request.prefill_end},
            {"first_token_ns", request.times.front()}, {"last_token_ns", request.times.back()},
            {"delivery_end_ns", request.delivery_end}, {"actual_input", request.prompt.size()},
            {"actual_output", request.generated.size()}, {"context_capacity", llama_n_ctx_seq(ctx)},
            {"occupied_at_first", request.occupied}, {"cache_hits", 0}, {"token_times_ns", request.times}};
        if (head) {
            auto steps = json::array();
            for (const auto &step : request.steps) {
                steps.push_back({{"depth", step.proposed}, {"proposed", step.proposed},
                    {"accepted", step.accepted}, {"rejected", step.proposed - step.accepted},
                    {"fallback", step.fallback}, {"bonus", step.bonus},
                    {"draft_ns", step.draft_ns}, {"verify_ns", step.verify_ns}});
            }
            lane["mtp_steps"] = std::move(steps);
        }
        lanes.push_back(std::move(lane));
        outputs.push_back({{"ids", request.generated}, {"bytes_hex", hex(request.bytes)}});
    }
    observed["dispatch"]["parallel_batches"] = trace_json(events);
    const json result = {{"visit", reset ? "reset" : "first"}, {"batch_start_ns", start},
        {"batch_end_ns", end}, {"requests", std::move(lanes)}, {"outputs", std::move(outputs)},
        {"clock_origin", "host monotonic"}, {"load_ns", reset ? json(nullptr) : json(load_ns)},
        {"reset_ns", reset_ns}, {"mtp_enabled", head != nullptr}, {"observed", std::move(observed)}};
    std::cout << result << std::endl;
}

} // namespace

int main() try {
    json job;
    std::cin >> job;
    const bool mtp = job.at("mtp");
    const int input = job.at("input_tokens");
    const int budget = job.at("output_tokens");
    const int capacity = job.at("context_capacity");
    const int count = job.at("concurrency");
    check(job.at("decoding") == "greedy", "Use greedy decoding");
    check(job.at("draft_depth") == (mtp ? draft_depth : 0), "Requested draft depth");
    check(input > 0 && budget > 0 && capacity > input && budget <= capacity - input,
          "Input and output must fit each sequence");
    check(count > 0 && count <= 8 && uint64_t(capacity) * count <= std::numeric_limits<uint32_t>::max(),
          "Sequence count or total context");
    check(job.at("input_files").is_array() && int(job.at("input_files").size()) == count,
          "Expected one input file per lane");

    std::vector<ids> prompts;
    for (const auto &name : job.at("input_files")) {
        std::ifstream file(name.get<std::string>());
        json tokens;
        file >> tokens;
        check(tokens.is_array() && int(tokens.size()) == input, "Input length");
        for (const auto &id : tokens) {
            check(id.is_number_integer() && id >= 0 && id <= std::numeric_limits<llama_token>::max(),
                  "Input token ID");
        }
        auto prompt = tokens.get<ids>();
        check(std::find(prompts.begin(), prompts.end(), prompt) == prompts.end(), "Duplicate lane input");
        prompts.push_back(std::move(prompt));
    }

    const ns load = now();
    Backend backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mtp = mtp;
    const std::string path = mtp ? job.at("draft_model").at("path") : job.at("model");
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    check(bool(model), "Model load");

    auto config = job.at("configuration");
    auto cp = llama_context_default_params();
    cp.n_rs_seq = mtp ? draft_depth : 0;
    cp.n_seq_max = uint32_t(count);
    cp.n_ctx = uint32_t(uint64_t(capacity) * count);
    cp.n_batch = config.at("batch");
    cp.n_ubatch = config.at("microbatch");
    cp.n_threads = cp.n_threads_batch = config.at("threads").get<int>();
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    check(bool(ctx), "Context allocation");
    check(llama_n_ctx_seq(ctx.get()) == uint32_t(capacity)
          && llama_n_seq_max(ctx.get()) == uint32_t(count), "Native sequence capacity");
    const int verify_rows = count * (mtp ? draft_depth + 1 : 1);
    check(llama_n_batch(ctx.get()) >= uint32_t(verify_rows)
          && llama_n_ubatch(ctx.get()) >= uint32_t(verify_rows), "Native generation batch capacity");
    std::unique_ptr<ParallelHead> head;
    if (mtp) head = std::make_unique<ParallelHead>(model.get(), ctx.get(), cp);
    const ns load_ns = now() - load;

    config["batch"] = llama_n_batch(ctx.get());
    config["microbatch"] = llama_n_ubatch(ctx.get());
    config["threads"] = llama_n_threads(ctx.get());
    config["cache_precision"] = "f16";
    config["lookup"] = false;
    config["prefix_reuse"] = false;
    config["speculation"] = "off";
    const json generation = {{"profile", job.at("generation").at("profile")},
        {"sampler_order", {"greedy"}}, {"parameters", {{"temperature", 0.0}}},
        {"seed", job.at("generation").at("seed")}, {"stopping", "eog-or-budget"}};
    json observed = {{"configuration", std::move(config)}, {"generation", generation},
        {"decoding", "greedy"}, {"clock", "CLOCK_MONOTONIC"},
        {"selection", job.at("explicit").get<bool>() ? "explicit" : "automatic"},
        {"draft_depth", head ? common_speculative_n_max(head->spec.get()) : 0},
        {"draft_model", mtp ? job.at("draft_model") : json(nullptr)},
        {"options", {{"gpu_layers", 999}, {"flash_attention", true}}},
        {"dispatch", {{"threads_batch", llama_n_threads_batch(ctx.get())}, {"sequences", llama_n_seq_max(ctx.get())}}}};
    if (head) observed["dispatch"]["draft_path"] = "draft-mtp";

    const auto *vocab = llama_model_get_vocab(model.get());
    for (bool reset : {false, true}) visit(prompts, budget, observed, vocab, ctx.get(), head.get(), reset, load_ns);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
