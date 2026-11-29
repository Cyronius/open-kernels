// SPDX-License-Identifier: MIT
#include "npue_pack.hpp"

#include "xlmr_tokenizer_gen.hpp"

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    const bool table = argc == 4 && std::string(argv[1]) == "xlmr-table";
    if (argc != 8 && !table) {
        std::cerr << "usage: pack-npue {bert|nomic|gte} CHECKPOINT SOURCE_REPO POOL SEQ TILE_N OUT\n"
                     "       pack-npue xlmr-table TOKENIZER_JSON OUT\n";
        return 2;
    }
    try {
        if (table) {
            // The fused GTE pack takes the tokenizer table alone (pack_gguf.py).
            const auto bytes = npue::generate_xlmr_tokenizer_table(argv[2]);
            std::ofstream file(argv[3], std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            if (!file) throw std::runtime_error("cannot write the tokenizer table");
            return 0;
        }
        const std::string arch = argv[1], dir = argv[2], repo = argv[3], pool = argv[4], out = argv[7];
        const auto seq = std::stoll(argv[5]);
        const auto tile_n = std::stoll(argv[6]);
        const auto layout = npue::gemm_b_layout(64, tile_n);
        auto log = +[](const std::string& message) { std::cout << message << '\n'; };
        if (arch == "bert") {
            npue::prepare_model(dir + "/model.safetensors", dir + "/vocab.txt", dir + "/config.json",
                                pool, repo, out, "", layout.json, layout.hash, 64, tile_n, seq, log);
        } else if (arch == "nomic") {
            npue::prepare_model_nomic(dir, pool, repo, out, layout.json, layout.hash, 64, tile_n, seq, log);
        } else if (arch == "gte") {
            npue::prepare_model_gte(dir, pool, repo, out, layout.json, layout.hash, 64, tile_n, seq, log);
        } else {
            throw std::invalid_argument("unknown embedding architecture");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
