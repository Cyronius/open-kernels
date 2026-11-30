// SPDX-License-Identifier: MIT
#include "npue_encoder.hpp"
#include "bert_attention.hpp"
#include "bert_attention_files.hpp"
#include "bert_fused_host.hpp"
#include "embedding_width.hpp"
#include "gte_sparse.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <io.h>

namespace {
using Json = nlohmann::json;

const char* const kNomic = "nomic-ai/nomic-embed-text-v1.5";
const char* const kGte = "Alibaba-NLP/gte-multilingual-base";

bool is_nomic_v15(const npue::enc::Embedder& model) {
    return model.source_repo() == kNomic;
}

void reply(std::FILE* out, const Json& response) {
    const auto record = response.dump(-1, ' ', true, Json::error_handler_t::replace);
    if (std::fputs(record.c_str(), out) == EOF || std::fputc('\n', out) == EOF ||
        std::fflush(out) == EOF)
        throw std::runtime_error("write to the embedding client failed");
}

// The requested output width: a Nomic Matryoshka width, a GTE prefix, or the model width.
size_t requested_dimensions(const Json& request, size_t width, bool nomic, bool gte) {
    if (!request.contains("dimensions")) return width;
    const auto& requested = request.at("dimensions");
    const bool nomic_width = nomic && (requested == 64 || requested == 128 ||
                                       requested == 256 || requested == 512);
    const bool gte_width = gte && requested >= 128 && requested <= width;
    if (!requested.is_number_integer() || (requested != width && !nomic_width && !gte_width)) {
        const auto supported = nomic ? "64, 128, 256, 512 or 768" :
            gte ? "128 through 768" : std::to_string(width);
        throw std::invalid_argument("supported dimensions are " + supported);
    }
    return requested.get<size_t>();
}

Json reduced_vectors(const std::vector<float>& values, size_t width, size_t dimensions, bool nomic) {
    auto vectors = Json::array();
    for (size_t offset = 0; offset < values.size(); offset += width) {
        const float* row = values.data() + offset;
        if (dimensions == width) {
            vectors.push_back(std::vector<float>(row, row + width));
            continue;
        }
        vectors.push_back(nomic ? npue::enc::nomic_matryoshka({row, width}, dimensions) :
                                 npue::enc::normalize_embedding_prefix({row, width}, dimensions));
    }
    return vectors;
}

// A callback that stores the GTE sparse vector of each input from its final states.
auto sparse_collector(const npue::enc::GteSparseHead& head, std::vector<Json>& sparse) {
    return [&head, &sparse](size_t index, std::span<const float> hidden, std::span<const int32_t> ids) {
        auto scores = head.score(hidden, ids);
        std::vector<int32_t> indices;
        std::vector<float> values;
        indices.reserve(scores.size());
        values.reserve(scores.size());
        for (const auto& [id, score] : scores) {
            indices.push_back(id);
            values.push_back(score);
        }
        sparse[index] = {{"indices", std::move(indices)}, {"values", std::move(values)}};
    };
}

Json embed(npue::enc::Embedder& model, const Json& request,
           const std::optional<npue::enc::GteSparseHead>& sparse_head,
           npue::npu::BertAttention* attention) {
    const bool text_input = request.contains("texts");
    if (!request.is_object() || text_input == request.contains("token_ids"))
        throw std::invalid_argument("provide either texts or token_ids");
    const auto& inputs = request.at(text_input ? "texts" : "token_ids");
    if (!inputs.is_array() || inputs.empty())
        throw std::invalid_argument("BERT embeddings require a nonempty array of inputs");
    const auto prompt = request.value("prompt_name", std::string{});
    const bool length_only = request.value("length_only", false);
    const bool profile = request.value("profile", false);
    if (length_only && !text_input)
        throw std::invalid_argument("length_only requires text inputs");
    const bool return_sparse = request.value("return_sparse", false);
    if (return_sparse && !sparse_head)
        throw std::invalid_argument("this embedding pack does not provide GTE sparse output");
    std::vector<Json> sparse;
    npue::enc::EmbedService::InspectRows inspect;
    if (return_sparse) {
        sparse.resize(inputs.size());
        inspect = sparse_collector(*sparse_head, sparse);
    }
    const auto width = static_cast<size_t>(model.hidden());
    const bool nomic = width == 768 && is_nomic_v15(model);
    const bool gte = width == 768 && model.source_repo() == kGte;
    const auto dimensions = requested_dimensions(request, width, nomic, gte);

    int64_t tokens = 0;
    double encode_ms = 0.0;
    const auto encode = [&](auto&& call) {
        model.set_request_timing(profile);
        if (!profile) return call();
        if (attention) attention->io_ms = attention->dispatch_ms = 0;
        const auto start = npue::enc::now_s();
        auto values = call();
        encode_ms = (npue::enc::now_s() - start) * 1000;
        return values;
    };
    std::vector<float> values;
    if (text_input) {
        const auto names = model.prompt_names();
        if (prompt.empty() && !names.empty())
            throw std::invalid_argument("prompt_name is required. Choose from " + npue::enc::join_names(names));
        if (!prompt.empty() && std::find(names.begin(), names.end(), prompt) == names.end())
            throw std::invalid_argument("unsupported prompt_name '" + prompt + "'");
        const auto texts = inputs.get<std::vector<std::string>>();
        if (length_only) return {{"ok", true}, {"fits", model.fits_texts(texts, prompt)}};
        values = encode([&] { return model.embed(texts, prompt, &tokens, inspect); });
    } else {
        if (!prompt.empty())
            throw std::invalid_argument("include the task prefix in token_ids when tokenizing");
        std::vector<std::vector<int32_t>> token_ids;
        token_ids.reserve(inputs.size());
        for (const auto& row : inputs) {
            if (!row.is_array())
                throw std::invalid_argument("token_ids must contain token sequences");
            auto& ids = token_ids.emplace_back();
            ids.reserve(row.size());
            for (const auto& token : row) {
                if (!token.is_number_integer() || token < 0 ||
                    token > (std::numeric_limits<int32_t>::max)())
                    throw std::invalid_argument("token IDs must be nonnegative int32 values");
                ids.push_back(token.get<int32_t>());
            }
        }
        values = encode([&] { return model.embed_token_ids(token_ids, &tokens, inspect); });
    }
    if (values.size() != inputs.size() * width ||
        !std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("encoder returned an invalid embedding");
    Json output = {{"ok", true}, {"tokens", tokens},
                   {"vectors", reduced_vectors(values, width, dimensions, nomic)}};
    if (return_sparse) output["sparse_vectors"] = std::move(sparse);
    if (profile) {
        const auto& device = model.last_request_timing();
        const auto& host = model.last_host_timing();
        output["stage_timings"] = {
            {"context_tokens", model.seq()},
            {"projection_dispatches", device.n_dispatch},
            {"encode_ms", encode_ms},
            {"stages_ms", {
                {"input_preparation", host.prepare_s * 1000},
                {"pooling", host.pooling_s * 1000},
                {"projection_npu", device.t_disp * 1000},
                {"projection_sync", (device.t_in + device.t_out) * 1000},
                {"projection_conversion_bias", (device.t_conv + device.t_bias) * 1000},
                {"host_attention", device.t_attn * 1000},
                {"host_softmax", device.t_hostsm * 1000},
                {"host_normalization", device.t_hostln * 1000},
                {"normalization_npu", device.t_device_norm * 1000},
                {"qkv_prepare_npu", device.t_device_qkv * 1000},
                {"host_activation", device.t_hostgelu * 1000},
                {"host_rotary", device.t_rope * 1000},
                {"attention_io", attention ? attention->io_ms : 0},
                {"attention_npu", attention ? attention->dispatch_ms : 0},
            }},
        };
    }
    return output;
}

Json embed_fused(npue::fused::Encoder& model, const Json& request,
                 const std::optional<npue::enc::GteSparseHead>& sparse_head) {
    const bool text_input = request.contains("texts");
    if (!request.is_object() || text_input == request.contains("token_ids"))
        throw std::invalid_argument("provide either texts or token_ids");
    const auto& inputs = request.at(text_input ? "texts" : "token_ids");
    if (!inputs.is_array() || inputs.empty())
        throw std::invalid_argument("BERT embeddings require a nonempty array of inputs");
    const auto prompt = request.value("prompt_name", std::string{});
    const bool length_only = request.value("length_only", false);
    const bool profile = request.value("profile", false);
    if (length_only && !text_input)
        throw std::invalid_argument("length_only requires text inputs");
    const bool return_sparse = request.value("return_sparse", false);
    if (return_sparse && !sparse_head)
        throw std::invalid_argument("this embedding pack does not provide GTE sparse output");
    const auto width = static_cast<size_t>(model.hidden());
    const bool nomic = model.source_repo() == kNomic;
    const auto dimensions = requested_dimensions(request, width, nomic, model.source_repo() == kGte);
    std::vector<std::vector<int32_t>> ids;
    if (text_input) {
        bool fits = true;
        ids = model.tokenize(inputs.get<std::vector<std::string>>(), model.prefix(prompt),
                             length_only ? &fits : nullptr);
        if (length_only) return {{"ok", true}, {"fits", fits}};
    } else {
        if (!prompt.empty())
            throw std::invalid_argument("include the task prefix in token_ids when tokenizing");
        for (const auto& row : inputs) {
            if (!row.is_array())
                throw std::invalid_argument("token_ids must contain token sequences");
            auto& tokens = ids.emplace_back();
            for (const auto& token : row) {
                if (!token.is_number_integer() || token < 0 ||
                    token > (std::numeric_limits<int32_t>::max)())
                    throw std::invalid_argument("token IDs must be nonnegative int32 values");
                tokens.push_back(token.get<int32_t>());
            }
        }
    }
    int64_t tokens = 0;
    const auto start = npue::enc::now_s();
    std::vector<Json> sparse(return_sparse ? ids.size() : 0);
    npue::fused::Inspect inspect;
    if (return_sparse) inspect = sparse_collector(*sparse_head, sparse);
    const auto values = model.embed(ids, &tokens, inspect);
    const auto encode_ms = (npue::enc::now_s() - start) * 1000;
    Json output = {{"ok", true}, {"tokens", tokens},
                   {"vectors", reduced_vectors(values, width, dimensions, nomic)}};
    if (return_sparse) output["sparse_vectors"] = std::move(sparse);
    if (profile) {
        const auto& timing = model.timing;
        output["stage_timings"] = {
            {"context_tokens", model.context()},
            {"projection_dispatches", timing.dispatches},
            {"encode_ms", encode_ms},
            {"stages_ms", {
                {"input_preparation", timing.prepare_s * 1000},
                {"pooling", timing.pooling_s * 1000},
                {"fused_npu", timing.npu_s * 1000},
                {"fused_sync", timing.sync_s * 1000},
            }},
        };
    }
    return output;
}
}

int main(int argc, char** argv) {
    // NPUE uses printf for diagnostics. Redirect the original stream, and use
    // the saved pipe for JSON records so the client sees no startup text.
    const int protocol_fd = _dup(_fileno(stdout));
    if (protocol_fd == -1) return 1;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> pipe(_fdopen(protocol_fd, "w"), std::fclose);
    if (!pipe) {
        _close(protocol_fd);
        return 1;
    }
    if (_dup2(_fileno(stderr), _fileno(stdout)) != 0) return 1;
    auto* protocol = pipe.get();
    try {
        if (argc != 3 && argc != 4)
            throw std::invalid_argument("usage: npue-worker PACK DESIGN [ATTENTION-DIRECTORY]");
        const auto serve = [&](const std::function<Json(const Json&)>& handle) {
            for (std::string line; std::getline(std::cin, line);) {
                try {
                    reply(protocol, handle(Json::parse(line)));
                } catch (const npue::InputTooLong& error) {
                    const auto message = "input " + std::to_string(error.index) + " is " +
                        std::to_string(error.n_tokens) + " tokens. The maximum is " +
                        std::to_string(error.limit) + " tokens.";
                    reply(protocol, {{"ok", false}, {"invalid", true}, {"error", message}});
                } catch (const Json::exception& error) {
                    reply(protocol, {{"ok", false}, {"invalid", true}, {"error", error.what()}});
                } catch (const std::invalid_argument& error) {
                    reply(protocol, {{"ok", false}, {"invalid", true}, {"error", error.what()}});
                }
            }
        };
        if (npue::fused::is_design(argv[2])) {
            if (argc != 3) throw std::invalid_argument("the fused BERT design takes no attention directory");
            npue::fused::Encoder fused(argv[1], argv[2]);
            std::optional<npue::enc::GteSparseHead> sparse;
            const auto& packed = fused.packed_model();
            if (packed.has("sparse.weight") || packed.has("sparse.bias"))
                sparse.emplace(packed, fused.unigram_special_ids());
            reply(protocol, {{"ok", true}, {"protocol", 1}, {"dimensions", fused.hidden()},
                             {"context", fused.context()}, {"npu_attention", false},
                             {"prompt_names", fused.prompt_names()}, {"sparse", bool(sparse)},
                             {"length_probe", true}});
            serve([&](const Json& request) { return embed_fused(fused, request, sparse); });
            return 0;
        }
        std::optional<npue::npu::BertAttentionFiles> files;
        if (argc == 4) files = npue::npu::load_bert_attention(argv[3]);
        std::unique_ptr<npue::npu::BertAttention> attention;
        const bool share_attention = argc == 4 && std::filesystem::exists(std::filesystem::path(argv[3]) / "full.elf");
        const auto projection_elf = std::filesystem::path(argv[2]) / "projection-elf";
        const bool has_projection_elf = std::filesystem::exists(projection_elf / "full.elf");
        bool device_attention = false;
        if (share_attention && has_projection_elf)
            throw std::runtime_error("select one BERT projection ELF");
        if (share_attention || has_projection_elf) {
            const auto directory = share_attention ? std::filesystem::path(argv[3]) : projection_elf;
            std::ifstream file(directory / "full.json");
            if (!file) throw std::runtime_error("full.elf has no full.json beside it");
            const auto meta = Json::parse(file);
            if (!std::filesystem::equivalent(meta.at("design").get<std::string>(),
                                             npue::enc::projection_directory(argv[2])))
                throw std::runtime_error("full.elf was composed from another projection design");
            unsigned norm_cores = 0;
            bool norm_by_batch = false;
            if (meta.contains("layernorm")) {
                norm_cores = meta.at("layernorm").at("cores_per_column").get<unsigned>();
                norm_by_batch = meta.at("layernorm").value("per_batch_config", false);
                if (norm_cores != 1 && norm_cores != 2)
                    throw std::runtime_error("invalid BERT LayerNorm core geometry");
            }
            if (!share_attention && !norm_cores)
                throw std::runtime_error("projection-only BERT ELF requires LayerNorm kernels");
            if (meta.contains("qkv_prepare")) {
                if (!files || !norm_cores ||
                    meta.at("qkv_prepare").at("layout").get<std::string>() != "batch,QKV,head,row,channel")
                    throw std::runtime_error("BERT QKV preparation requires compatible NPU attention");
                device_attention = true;
            }
            npue::npu::full_elf() = std::make_shared<npue::npu::ElfContext>(
                (directory / "full.elf").string(), norm_cores, device_attention, norm_by_batch);
        }
        npue::enc::Embedder model({argv[1], argv[2], 12, 1});
        std::optional<npue::enc::GteSparseHead> sparse;
        const auto& packed = model.packed_model();
        if (model.source_repo() == "Alibaba-NLP/gte-multilingual-base" &&
            (packed.has("sparse.weight") || packed.has("sparse.bias")))
            sparse.emplace(packed, model.unigram_special_ids());
        if (is_nomic_v15(model)) model.enable_nomic_dynamic_rope();
        if (files) {
            if (files->sequence != model.seq() || files->heads != npue::enc::g_heads ||
                files->head_width != npue::enc::g_head_dim)
                throw std::runtime_error("BERT attention geometry disagrees with the encoder");
            attention = std::make_unique<npue::npu::BertAttention>(
                files->image, files->instructions, model.seq(), files->heads, files->head_width,
                npue::enc::bf16_fill, npue::enc::bf16_read, share_attention, device_attention);
            const auto release_attention_config = [&] {
                if (!share_attention && npue::npu::full_elf()) npue::npu::full_elf()->invalidate();
            };
            if (device_attention) {
                model.set_device_attention([&, release_attention_config](
                        const auto& qkv, const auto& mask, const auto& output, auto batch) {
                    attention->run_device(qkv, mask, output, batch);
                    release_attention_config();
                });
            } else {
                model.set_attention_probe([&, release_attention_config](
                        const auto& qkv, const auto& mask, auto& output, auto batch) {
                    (*attention)(qkv, mask, output, batch);
                    release_attention_config();
                });
            }
            files.reset();
        }
        reply(protocol, {{"ok", true}, {"protocol", 1}, {"dimensions", model.hidden()},
                         {"context", model.seq()}, {"npu_attention", bool(attention)},
                         {"prompt_names", model.prompt_names()}, {"sparse", bool(sparse)},
                         {"length_probe", true}});
        serve([&](const Json& request) {
            if (auto& elf = npue::npu::full_elf()) elf->invalidate();
            return embed(model, request, sparse, attention.get());
        });
    } catch (const std::exception& error) {
        try {
            reply(protocol, {{"ok", false}, {"error", error.what()}});
        } catch (const std::exception&) {
            std::fprintf(stderr, "%s\n", error.what());
        }
        return 1;
    }
    return 0;
}
