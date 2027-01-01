// The logits of stock llama.cpp along a given text: teacher MODEL IDS.json PROMPT OUT.f32
// The prompt goes in whole and every later token alone, with the settings of the benchmark adapter.
#include <llama.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

int main(int argc, char **argv) {
    check(argc == 5, "Use teacher MODEL IDS.json PROMPT OUT.f32");
    std::ifstream file(argv[2]);
    std::vector<llama_token> ids;
    char mark;
    check(bool(file >> mark) && mark == '[', "IDs");
    for (llama_token id; file >> id;) { ids.push_back(id); file >> mark; }
    const int prompt = std::atoi(argv[3]), total = int(ids.size());
    check(prompt > 0 && prompt < total, "Prompt length");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto *model = llama_model_load_from_file(argv[1], mp);
    check(model, "Model load");
    auto cp = llama_context_default_params();
    cp.n_seq_max = 1;
    cp.n_ctx = uint32_t(total + 8);
    cp.n_batch = 2048;
    cp.n_ubatch = 2048;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "Context");
    const size_t words = size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    auto *out = std::fopen(argv[4], "wb");
    check(out, "Output file");
    // Without marks a batch gives the logits of its last token.
    auto decode = [&](int from, int count) {
        check(llama_decode(ctx, llama_batch_get_one(ids.data() + from, count)) == 0, "Decode");
    };
    auto keep = [&] { check(std::fwrite(llama_get_logits_ith(ctx, -1), 4, words, out) == words, "Write"); };
    for (int at = 0; at < prompt; at += 2048) decode(at, std::min(2048, prompt - at));
    keep();
    for (int at = prompt; at + 1 < total; ++at) { decode(at, 1); keep(); }
    check(std::fclose(out) == 0, "Close");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
