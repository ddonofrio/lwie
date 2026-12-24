// Runs a tiny qwen4exp model with llama.cpp at
// 7b923e60af99239b876f33c192b736623ab573cf and writes what each stage gives.
// `../../reference.rs` builds the same weights and compares
// `../../../src/reference` with these files. Build and run from this folder,
// with the checkout in $LLAMA:
//
//   cmake -S "$LLAMA" -B /tmp/llama -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF
//     -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_COMMON=OFF
//   cmake --build /tmp/llama --target llama
//   c++ -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" generate.cpp $(find /tmp/llama -name libllama.a)
//     $(find /tmp/llama -name libggml.a) $(find /tmp/llama -name libggml-cpu.a) $(find /tmp/llama -name libggml-base.a)
//     -lpthread -ldl -o /tmp/generate
//   /tmp/generate . /tmp/tiny-qwen4.gguf
//
// The files hold one row per token, little-endian. `draft_hidden.f32` and
// `draft_experts.i32` hold DEPTH rows for each start, from 1 known token. A weight is
// base + scale * r, with r from splitmix64 seeded by the FNV-1a digest of the
// tensor's name. Every scale is a power of two, so the f32 is the same on any host.
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static const int WIDTH = 16, VOCAB = 64, BLOCKS = 4, STREAMS = 4, RANK = 8;
static const int EXPERTS = 8, USED = 3, EXPERT_WIDTH = 12, SHARED_WIDTH = 10;
static const int HEADS = 4, KV_HEADS = 2, HEAD = 12, ROPE = 8;
static const int INDEXER_HEADS = 4, INDEXER_HEAD = 10, POOL = 4, BUDGET = 8;
static const int STATE = 8, KEY_HEADS = 2, VALUE_HEADS = 4, TAPS = 4;
static const int TABLE_WIDTH = 4, TABLE_ROWS = 64, TOKENS = 43, END = 5;
// The prediction block follows the trunk. A chain is one draft of DEPTH steps.
static const int PREDICTION = BLOCKS, DEPTH = 6;

static std::string folder;

static void require(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "failed: %s\n", what);
        exit(1);
    }
}

static void fill(const char * name, float base, float scale, float * out, size_t count) {
    uint64_t state = 0xcbf29ce484222325ull;
    for (const char * c = name; *c; ++c) state = (state ^ (uint8_t) *c) * 0x100000001b3ull;
    for (size_t i = 0; i < count; ++i) {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const float r = (float) ((int32_t) (z >> 40) - (1 << 23)) / (float) (1 << 23); // [-1, 1), exact
        out[i] = base + scale * r;
    }
}

struct Writer {
    gguf_context * file = gguf_init_empty();
    ggml_context * data = ggml_init({ 16u << 20, nullptr, false });

    void integer(const char * key, uint32_t value) { gguf_set_val_u32(file, (std::string("qwen4exp.") + key).c_str(), value); }
    void real(const char * key, float value) { gguf_set_val_f32(file, (std::string("qwen4exp.") + key).c_str(), value); }
    template <class T> void array(const char * key, gguf_type type, const std::vector<T> & values) {
        gguf_set_arr_data(file, (std::string("qwen4exp.") + key).c_str(), type, values.data(), values.size());
    }
    void tensor(const std::string & name, std::vector<int64_t> shape, float base = 0.0f, float scale = 0.5f) {
        ggml_tensor * t = ggml_new_tensor(data, GGML_TYPE_F32, (int) shape.size(), shape.data());
        ggml_set_name(t, name.c_str());
        fill(name.c_str(), base, scale, (float *) t->data, ggml_nelements(t));
        gguf_add_tensor(file, t);
    }
    void norm(const std::string & name, int64_t width) { tensor(name, { width }, 1.0f, 0.25f); }
};

static void write_model(const char * path) {
    Writer w;
    gguf_set_val_str(w.file, "general.architecture", "qwen4exp");
    gguf_set_val_str(w.file, "tokenizer.ggml.model", "no_vocab");
    w.integer("vocab_size", VOCAB);
    w.integer("block_count", BLOCKS + 1);
    w.integer("nextn_predict_layers", 1);
    w.integer("context_length", 256);
    w.integer("embedding_length", WIDTH);
    w.integer("attention.head_count", HEADS);
    w.integer("attention.head_count_kv", KV_HEADS);
    w.integer("attention.key_length", HEAD);
    w.integer("attention.value_length", HEAD);
    w.real("attention.layer_norm_rms_epsilon", 1e-6f);
    w.integer("expert_count", EXPERTS);
    w.integer("expert_used_count", USED);
    w.integer("expert_feed_forward_length", EXPERT_WIDTH);
    w.integer("expert_shared_feed_forward_length", SHARED_WIDTH);
    w.integer("hyper_connection.count", STREAMS);
    w.integer("hyper_connection.low_rank", RANK);
    w.integer("attention.indexer.head_count", INDEXER_HEADS);
    w.integer("attention.indexer.key_length", INDEXER_HEAD);
    w.integer("attention.indexer.top_k", BUDGET);
    w.integer("ssm.conv_kernel", TAPS);
    w.integer("ssm.state_size", STATE);
    w.integer("ssm.group_count", KEY_HEADS);
    w.integer("ssm.time_step_rank", VALUE_HEADS);
    w.integer("ssm.inner_size", STATE * VALUE_HEADS);
    w.real("rope.freq_base", 10000.0f);
    w.integer("rope.dimension_count", ROPE);
    w.array<int32_t>("rope.dimension_sections", GGUF_TYPE_INT32, { 2, 1, 1, 0 });
    // Block 2 and the prediction block have full attention.
    w.array<uint8_t>("attention.recurrent_layers", GGUF_TYPE_BOOL, { 1, 1, 0, 1, 0 });
    w.array<uint32_t>("attention.compress_ratios", GGUF_TYPE_UINT32, { 0, 0, POOL, 0, POOL });
    w.array<uint32_t>("ple.layers", GGUF_TYPE_UINT32, { 1 });
    w.integer("ple.ngram_size", 3);
    w.integer("ple.heads_per_ngram", 2);
    w.integer("ple.conv_kernel", TAPS);
    w.integer("ple.eos_token_id", END);
    w.integer("embedding_length_per_layer_input", TABLE_WIDTH);
    w.array<uint64_t>("ple.layer_multipliers", GGUF_TYPE_UINT64, { 98765432109876543ull, 123456789012345677ull, 55555555555555555ull });
    w.array<uint64_t>("ple.head_offsets", GGUF_TYPE_UINT64, { 0, 11, 24, 41 });
    w.array<uint64_t>("ple.head_vocab_sizes", GGUF_TYPE_UINT64, { 11, 13, 17, 19 });

    const int wide = WIDTH * STREAMS, values = STATE * VALUE_HEADS, qkv = 2 * STATE * KEY_HEADS + values;
    w.tensor("token_embd.weight", { WIDTH, VOCAB }, 0.0f, 1.0f);
    w.tensor("output.weight", { WIDTH, VOCAB });
    w.norm("output_hc_norm.weight", wide);
    w.tensor("output_hc_down.weight", { wide, RANK });
    w.tensor("output_hc_up.weight", { RANK, wide });
    w.tensor("per_layer_token_embd.weight", { TABLE_WIDTH, TABLE_ROWS }, 0.0f, 1.0f);
    for (int block = 0; block <= PREDICTION; ++block) {
        const std::string p = "blk." + std::to_string(block) + ".";
        for (const char * part : { "attn", "ffn" }) {
            const std::string mix = p + "hc_" + part;
            w.norm(mix + "_norm.weight", wide);
            w.tensor(mix + "_down_inject.weight", { wide, RANK + STREAMS });
            w.tensor(mix + "_up.weight", { RANK, wide });
        }
        if (block == 2 || block == PREDICTION) {
            w.tensor(p + "attn_q.weight", { WIDTH, 2 * HEADS * HEAD });
            w.tensor(p + "attn_k.weight", { WIDTH, KV_HEADS * HEAD });
            w.tensor(p + "attn_v.weight", { WIDTH, KV_HEADS * HEAD });
            w.tensor(p + "attn_output.weight", { HEADS * HEAD, WIDTH });
            w.norm(p + "attn_q_norm.weight", HEAD);
            w.norm(p + "attn_k_norm.weight", HEAD);
            w.tensor(p + "indexer.q_proj.weight", { WIDTH, INDEXER_HEADS * INDEXER_HEAD });
            w.tensor(p + "indexer.k_proj.weight", { WIDTH, INDEXER_HEAD });
            w.norm(p + "indexer.q_norm.weight", INDEXER_HEAD);
            w.norm(p + "indexer.k_norm.weight", INDEXER_HEAD);
        } else {
            w.tensor(p + "attn_qkv_gate.weight", { WIDTH, qkv + values });
            w.tensor(p + "ssm_conv1d.weight", { TAPS, qkv });
            w.tensor(p + "ssm_beta_alpha.weight", { WIDTH, 2 * VALUE_HEADS });
            w.tensor(p + "ssm_a", { VALUE_HEADS }, -1.0f, 0.5f);
            w.tensor(p + "ssm_dt.bias", { VALUE_HEADS }, 0.0f, 1.0f);
            w.norm(p + "ssm_norm.weight", STATE);
            w.tensor(p + "ssm_out.weight", { values, WIDTH });
        }
        if (block == 1) {
            w.tensor(p + "ple_key.weight", { WIDTH, wide });
            w.tensor(p + "ple_value.weight", { WIDTH, WIDTH });
            w.tensor(p + "ple_conv1d.weight", { TAPS, wide });
            w.norm(p + "ple_norm_conv.weight", wide);
            w.norm(p + "ple_norm_key.weight", wide);
            w.norm(p + "ple_norm_query.weight", wide);
        }
        if (block == PREDICTION) {
            w.tensor(p + "nextn.eh_proj.weight", { 2 * WIDTH, WIDTH });
            w.norm(p + "nextn.enorm.weight", WIDTH);
            w.norm(p + "nextn.hnorm.weight", wide);
            w.norm(p + "nextn.hc_head_norm.weight", wide);
            w.tensor(p + "nextn.hc_head_down.weight", { wide, RANK });
            w.tensor(p + "nextn.hc_head_up.weight", { RANK, wide });
        }
        w.tensor(p + "ffn_gate_inp.weight", { WIDTH, EXPERTS });
        w.tensor(p + "ffn_gate_exps.weight", { WIDTH, EXPERT_WIDTH, EXPERTS });
        w.tensor(p + "ffn_up_exps.weight", { WIDTH, EXPERT_WIDTH, EXPERTS });
        w.tensor(p + "ffn_down_exps.weight", { EXPERT_WIDTH, WIDTH, EXPERTS });
        w.tensor(p + "ffn_gate_inp_shexp.weight", { WIDTH });
        w.tensor(p + "ffn_gate_shexp.weight", { WIDTH, SHARED_WIDTH });
        w.tensor(p + "ffn_up_shexp.weight", { WIDTH, SHARED_WIDTH });
        w.tensor(p + "ffn_down_shexp.weight", { SHARED_WIDTH, WIDTH });
    }
    require(gguf_write_to_file(w.file, path, false), "write the model");
    gguf_free(w.file);
    ggml_free(w.data);
}

// The graph gives both mixes of a block the same name, so a repeated name keeps
// each value: the mixer's comes first, then the experts'.
typedef std::map<std::string, std::vector<std::vector<uint8_t>>> Seen;

static bool observe(ggml_tensor * t, bool ask, void * data) {
    static const char * const NAMES[] = { "hc_mixed", "l_last", "linear_attn_out", "attn_output", "ffn_out",
        "ffn_moe_topk", "ffn_moe_weights_norm", "indexer_score", "indexer_sel", "h_nextn", "result_norm", "result_output" };
    const std::string name = t->name;
    bool wanted = false;
    for (const char * known : NAMES) wanted |= name == known || name.rfind(std::string(known) + "-", 0) == 0;
    if (!wanted || ask) return wanted;
    // Copy row by row: a view can have gaps.
    std::vector<uint8_t> bytes;
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    require(ggml_is_contiguous_1(t) || t->nb[0] == ggml_type_size(t->type), "contiguous rows");
    for (int64_t k = 0; k < t->ne[2]; ++k)
        for (int64_t j = 0; j < t->ne[1]; ++j) {
            const uint8_t * from = (const uint8_t *) t->data + k * t->nb[2] + j * t->nb[1];
            bytes.insert(bytes.end(), from, from + row);
        }
    (*(Seen *) data)[name].push_back(bytes);
    return true;
}

static void save(const char * name, const std::vector<uint8_t> & bytes) {
    const std::string path = folder + "/" + name;
    FILE * file = fopen(path.c_str(), "wb");
    require(file && fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() && !fclose(file), path.c_str());
}

static void save(const char * name, const Seen & seen, const std::vector<std::string> & parts, size_t at, size_t bytes) {
    std::vector<uint8_t> all;
    for (const std::string & part : parts) {
        const auto found = seen.find(part);
        require(found != seen.end() && found->second.size() > at, part.c_str());
        require(found->second[at].size() == bytes, "size of a captured tensor");
        all.insert(all.end(), found->second[at].begin(), found->second[at].end());
    }
    save(name, all);
}

// One step of the prediction block at `position`: its token and the streams it continues.
static void add(llama_batch_ext * batch, int position, uint8_t token, const float * streams) {
    const int at = llama_batch_ext_add_token(batch, 0, token);
    require(at >= 0, "add a token");
    require(llama_batch_ext_set_pos(batch, at, &position), "set a position");
    require(llama_batch_ext_set_output_logits(batch, at, true), "ask for logits");
    require(llama_batch_ext_set_embd_state(batch, at, { streams, 1, WIDTH * STREAMS }), "set the streams");
}

// Drives the prediction block as common/speculative.cpp does for `draft-mtp`:
// every token of the text goes in with the trunk's streams of the token before
// it, zero for the first. A draft then removes the later rows and goes on from
// its own streams. Here it is fed the text's tokens, not its guesses.
static void save_draft(llama_model * model, llama_context_params cp, const std::vector<uint8_t> & tokens, const std::vector<uint8_t> & trunk) {
    Seen seen;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.cb_eval_user_data = &seen;
    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx, "create the prediction context");
    llama_set_embeddings_nextn(ctx, true, true);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    const int wide = WIDTH * STREAMS;
    std::vector<float> streams(wide * (TOKENS + 1), 0.0f);
    memcpy(streams.data() + wide, trunk.data(), trunk.size());
    for (int i = 0; i < TOKENS; ++i) add(batch, i, tokens[i], &streams[i * wide]);
    seen.clear();
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "run the text");
    const std::string block = "-" + std::to_string(PREDICTION);
    const size_t row = 4u * TOKENS;
    save("draft_streams.f32", seen, { "h_nextn" + block }, 0, row * wide);
    save("draft_logits.f32", seen, { "result_output" }, 0, row * VOCAB);

    std::vector<uint8_t> hidden, experts;
    for (int start = TOKENS - DEPTH; start >= 1; --start) {
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, start - 1, -1), "remove the later rows");
        std::vector<float> state(&streams[(start - 1) * wide], &streams[start * wide]);
        std::vector<uint8_t> chain_hidden, chain_experts;
        for (int step = 0; step < DEPTH; ++step) {
            llama_batch_ext_clear(batch);
            add(batch, start - 1 + step, tokens[start - 1 + step], state.data());
            seen.clear();
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "run a step");
            const std::vector<uint8_t> & last = seen.at("result_norm").at(0), & chosen = seen.at("ffn_moe_topk" + block).at(0);
            require(last.size() == 4 * WIDTH && chosen.size() == 4 * USED, "size of a step");
            chain_hidden.insert(chain_hidden.end(), last.begin(), last.end());
            chain_experts.insert(chain_experts.end(), chosen.begin(), chosen.end());
            memcpy(state.data(), llama_get_embeddings_nextn_ith(ctx, 0), 4 * wide);
        }
        hidden.insert(hidden.begin(), chain_hidden.begin(), chain_hidden.end());
        experts.insert(experts.begin(), chain_experts.begin(), chain_experts.end());
    }
    save("draft_hidden.f32", hidden);
    save("draft_experts.i32", experts);
    llama_batch_ext_free(batch);
    llama_free(ctx);
}

int main(int argc, char ** argv) {
    require(argc == 3, "usage: generate <folder> <model.gguf>");
    folder = argv[1];
    write_model(argv[2]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    require(model, "load the model");

    Seen seen;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = observe;
    cp.cb_eval_user_data = &seen;
    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx, "create the context");
    seen.clear();

    std::vector<uint8_t> tokens(TOKENS);
    uint32_t state = 1;
    for (uint8_t & token : tokens) token = (uint8_t) ((state = state * 1103515245u + 12345u) >> 16) % VOCAB;
    tokens[9] = tokens[22] = tokens[23] = END;
    llama_batch batch = llama_batch_init(TOKENS, 0, 1);
    batch.n_tokens = TOKENS;
    for (int i = 0; i < TOKENS; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    require(llama_decode(ctx, batch) == 0, "decode");
    for (const auto & part : seen) fprintf(stderr, "%s x%zu, %zu bytes\n", part.first.c_str(), part.second.size(), part.second[0].size());

    // Equal scores at the cut would leave the selection to the sort.
    const std::vector<uint8_t> & bytes = seen["indexer_score-2"].at(0);
    const size_t blocks = bytes.size() / 4 / TOKENS, kept = BUDGET / POOL;
    int dropped = 0;
    for (int i = 0; i < TOKENS; ++i) {
        std::vector<float> row(blocks);
        memcpy(row.data(), bytes.data() + i * blocks * 4, blocks * 4);
        row.resize((i + 1) / POOL);
        std::sort(row.rbegin(), row.rend());
        if (row.size() <= kept) continue;
        ++dropped;
        require(row[kept - 1] - row[kept] > 1e-4f, "a clear score cut");
    }
    fprintf(stderr, "%d tokens attend to a part of their blocks\n", dropped);

    const size_t row = 4u * TOKENS;
    save("tokens.u8", tokens);
    save("mixer_in.f32", seen, { "hc_mixed-0", "hc_mixed-1", "hc_mixed-2", "hc_mixed-3" }, 0, row * WIDTH);
    save("mixer_out.f32", seen, { "linear_attn_out-0", "linear_attn_out-1", "attn_output-2", "linear_attn_out-3" }, 0, row * WIDTH);
    save("experts_in.f32", seen, { "hc_mixed-0", "hc_mixed-1", "hc_mixed-2", "hc_mixed-3" }, 1, row * WIDTH);
    save("experts_out.f32", seen, { "ffn_out-0", "ffn_out-1", "ffn_out-2", "ffn_out-3" }, 0, row * WIDTH);
    save("experts.i32", seen, { "ffn_moe_topk-0", "ffn_moe_topk-1", "ffn_moe_topk-2", "ffn_moe_topk-3" }, 0, row * USED);
    save("expert_weights.f32", seen, { "ffn_moe_weights_norm-0", "ffn_moe_weights_norm-1", "ffn_moe_weights_norm-2", "ffn_moe_weights_norm-3" }, 0, row * USED);
    save("streams.f32", seen, { "l_last-0", "l_last-1", "l_last-2", "l_last-3" }, 0, row * WIDTH * STREAMS);
    save("final.f32", seen, { "result_norm" }, 0, row * WIDTH);
    save("logits.f32", seen, { "result_output" }, 0, row * VOCAB);

    const std::vector<uint8_t> & mask = seen["indexer_sel-2"].at(0);
    const size_t cells = mask.size() / row;
    require(mask.size() == cells * row && cells >= TOKENS, "an f32 selection mask");
    std::vector<uint8_t> selected;
    for (int i = 0; i < TOKENS; ++i)
        for (int j = 0; j < TOKENS; ++j) {
            float value;
            memcpy(&value, mask.data() + 4 * (i * cells + j), 4);
            selected.push_back(value == 0.0f);
        }
    save("selected.u8", selected);
    save_draft(model, cp, tokens, seen["l_last-3"].at(0));
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
