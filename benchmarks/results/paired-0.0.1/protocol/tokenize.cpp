// Read the GGUF vocabulary only. Special token parsing is explicit per segment.
#include <llama.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    auto params=llama_model_default_params();
    params.vocab_only=true;
    auto* model=llama_model_load_from_file(argv[1],params);
    if (!model) return 1;
    auto* vocab=llama_model_get_vocab(model);
    nlohmann::json parts;
    std::cin >> parts;
    for (const auto& part: parts) {
        auto body=part.at("text").get<std::string>();
        std::vector<llama_token> ids(body.size()+1);
        auto size=llama_tokenize(vocab,body.data(),body.size(),ids.data(),ids.size(),false,part.at("special"));
        if (size<0) return 1;
        ids.resize(size);
        std::cout << nlohmann::json(ids) << '\n';
    }
    llama_model_free(model);
}
