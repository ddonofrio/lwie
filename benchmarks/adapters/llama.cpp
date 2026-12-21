// Standalone adapter. Link the unmodified stock llama.cpp libraries.
#include <llama.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using json = nlohmann::json;
using ns = int64_t;
using ids = std::vector<llama_token>;

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static ns now() {
    timespec t{};
    check(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "Monotonic clock");
    return ns(t.tv_sec)*1000000000 + t.tv_nsec;
}

struct Lane {
    ids prompt;
    ids generated;
    std::vector<ns> times;
    std::string bytes;
    int32_t logit = -1;
    int32_t occupied = 0;
    bool stopped = false;
};

static std::string hex(const std::string &bytes) {
    std::string result;
    for (unsigned char c : bytes) {
        const char *digits = "0123456789abcdef";
        result += digits[c >> 4];
        result += digits[c & 15];
    }
    return result;
}

static void add(llama_batch_ext *batch, int i, llama_token id, llama_pos pos, bool logits, Lane &lane) {
    int index = llama_batch_ext_add_token(batch, i, id);
    check(index >= 0 && llama_batch_ext_set_pos(batch, index, &pos)
          && llama_batch_ext_set_output_logits(batch, index, logits), "Batch entry");
    if (logits) lane.logit = index;
}

static void decode(llama_context *ctx, llama_batch_ext *batch) {
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Prompt or generation failed");
}

static void trial(const json &job, const json &observed, const llama_vocab *vocab,
                  llama_context *ctx, llama_batch_ext *batch, std::vector<Lane> &lanes,
                  bool reset, ns load_ns) {
    int count = int(lanes.size());
    int n = int(lanes.front().prompt.size());
    int budget = job.at("output_tokens");
    const int width = int(llama_n_batch(ctx))/count;
    check(width > 0, "Context batch size");
    auto sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
        llama_sampler_init_greedy(), llama_sampler_free);
    for (auto &lane : lanes) {
        lane.stopped = false;
        lane.generated.clear();
        lane.generated.reserve(budget);
        lane.times.clear();
        lane.times.reserve(budget);
        lane.bytes.clear();
        lane.bytes.reserve(8*budget);
    }
    ns start = now();
    if (reset) llama_memory_clear(llama_get_memory(ctx), true);
    ns pre = now();
    for (int base = 0; base < n; base += width) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            for (int j = base; j < std::min(n, base+width); ++j) {
                add(batch, i, lanes[i].prompt[j], j, j == n-1, lanes[i]);
            }
        }
        decode(ctx, batch);
    }
    llama_synchronize(ctx);
    ns pre_end = now();
    for (int i = 0; i < count; ++i) {
        lanes[i].occupied = llama_memory_seq_pos_max(llama_get_memory(ctx), i)+1;
    }
    for (int step = 0; step < budget; ++step) {
        int active = 0;
        for (auto &lane : lanes) {
            if (lane.stopped) continue;
            llama_token id = llama_sampler_sample(sampler.get(), ctx, lane.logit);
            bool eog = llama_vocab_is_eog(vocab, id);
            char piece[8192];
            int len = eog ? 0 : llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
            check(len >= 0, "Decoded piece size");
            lane.times.push_back(now());
            lane.generated.push_back(id);
            lane.bytes.append(piece, size_t(len));
            lane.stopped = eog;
            if (!eog) ++active;
        }
        if (step+1 == budget || !active) break;
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            auto &lane = lanes[i];
            if (!lane.stopped) add(batch, i, lane.generated.back(), n+step, true, lane);
        }
        decode(ctx, batch);
    }
    ns end = now();
    json requests = json::array(), outputs = json::array();
    for (int i = 0; i < count; ++i) {
        const auto &lane = lanes[i];
        requests.push_back({{"request_id", "r"+std::to_string(i)}, {"arrival_ns", start},
            {"prefill_start_ns", pre}, {"prefill_end_ns", pre_end}, {"first_token_ns", lane.times.front()},
            {"last_token_ns", lane.times.back()}, {"delivery_end_ns", end}, {"actual_input", n},
            {"actual_output", lane.generated.size()}, {"context_capacity", llama_n_ctx_seq(ctx)},
            {"occupied_at_first", lane.occupied}, {"cache_hits", 0}, {"token_times_ns", lane.times}});
        outputs.push_back({{"ids", lane.generated}, {"bytes_hex", hex(lane.bytes)}});
    }
    json result={{"visit",reset?"reset":"first"},{"batch_start_ns",start},{"batch_end_ns",end},
        {"requests",requests},{"outputs",outputs},{"clock_origin","host monotonic"},
        {"load_ns",reset?json(nullptr):json(load_ns)},{"reset_ns",reset?pre-start:0},
        {"mtp_enabled",false},{"observed",observed}};
    std::cout << result << std::endl;
}

#include "mtp.hpp"

int main() try {
    json job;
    std::cin >> job;
    bool mtp=job.at("mtp");
    check(job.at("decoding")=="greedy", "Use greedy decoding");
    if(mtp)check(job.at("concurrency")==1 && job.at("draft_depth")==4,"MTP requires one sequence and four draft tokens");
    auto config = job.at("configuration");
    std::vector<Lane> lanes;
    for (const auto &name : job.at("input_files")) {
        std::ifstream file(name.get<std::string>());
        json tokens;
        file >> tokens;
        check(tokens.is_array() && tokens.size()==job.at("input_tokens") && !tokens.empty(), "Input length");
        lanes.emplace_back();
        lanes.back().prompt=tokens.get<ids>();
    }
    check(!lanes.empty() && lanes.size()==job.at("concurrency") && job.at("output_tokens").get<int>()>0, "Request count");
    ns load = now();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mtp=mtp;
    // The pinned combined GGUF contains the target plus the verified 15 tensors.
    std::string path=mtp?job.at("draft_model").at("path"):job.at("model");
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(path.c_str(), mp), llama_model_free);
    check(bool(model), "Model load");
    auto cp = llama_context_default_params();
    cp.n_rs_seq=mtp?4:0;
    cp.n_seq_max = uint32_t(lanes.size());
    cp.n_ctx = cp.n_seq_max*job.at("context_capacity").get<uint32_t>();
    cp.n_batch = config.at("batch");
    cp.n_ubatch = config.at("microbatch");
    cp.n_threads = cp.n_threads_batch = config.at("threads").get<int>();
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(),cp), llama_free);
    check(bool(ctx), "Context allocation");
    auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    check(bool(batch), "Batch allocation");
    std::unique_ptr<Head> head;
    if(mtp)head=std::make_unique<Head>(model.get(),ctx.get(),cp);
    ns load_ns = now()-load;
    config["batch"]=llama_n_batch(ctx.get());
    config["microbatch"]=llama_n_ubatch(ctx.get());
    config["threads"]=llama_n_threads(ctx.get());
    config["cache_precision"]="f16";
    config["lookup"]=false;
    config["prefix_reuse"]=false;
    config["speculation"]="off";
    json gen={{"profile",job.at("generation").at("profile")},{"sampler_order",{"greedy"}},
              {"parameters",{{"temperature",0.0}}},{"seed",job.at("generation").at("seed")},
              {"stopping","eog-or-budget"}};
    json observed={{"configuration",config},{"generation",gen},{"decoding","greedy"},
        {"clock","CLOCK_MONOTONIC"},{"selection",job.at("explicit").get<bool>()?"explicit":"automatic"},
        {"draft_depth",0},{"draft_model",nullptr},{"options",{{"gpu_layers",999},{"flash_attention",true}}},
        {"dispatch",{{"threads_batch",llama_n_threads_batch(ctx.get())},{"sequences",llama_n_seq_max(ctx.get())}}}};
    if(mtp){
        observed["draft_model"]=job.at("draft_model");
        observed["draft_depth"]=common_speculative_n_max(head->spec.get());
        observed["dispatch"]["draft_path"]="draft-mtp";
    }
    for (bool reset : {false,true}) {
        if(mtp)mtp_trial(job,observed,llama_model_get_vocab(model.get()),ctx.get(),*head,lanes[0].prompt,reset,load_ns);
        else trial(job,observed,llama_model_get_vocab(model.get()),ctx.get(),batch.get(),lanes,reset,load_ns);
    }
    head.reset();
    batch.reset();
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch(const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
