// SPDX-License-Identifier: MIT
#pragma once
// Host of the fused BERT encoder (open_kernels/designs/bert_fused): texts to unit vectors, 2026-11-29.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "npue.hpp"
#include "tokenizer.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_xclbin.h"

namespace npue::fused {

inline constexpr int kRows = 8, kMaxWidth = 1024, kMaxTokens = 512;
inline constexpr size_t kElement = 8192;

struct Timing {
    double prepare_s = 0, sync_s = 0, npu_s = 0, pooling_s = 0;
    int dispatches = 0;
};

inline bool is_design(const std::filesystem::path& design) {
    return std::filesystem::exists(design / "bert_fused" / "design.json");
}

class Encoder {
    struct Placed {
        size_t index;
        int offset, length;
    };
    struct Set {
        xrt::bo mask, x, kv, out;
        xrt::run run;
        std::vector<Placed> texts;
        int cores = 0;
    };

    npue::File pack_;
    npue::Tokenizer tokenizer_;
    const float *word_ = nullptr, *position_ = nullptr, *type_ = nullptr;
    int64_t vocab_ = 0;
    // Width 384: 32 cores, 256 tokens a slot. Width 768 and 1024: 16 cores, 128 tokens a slot (bert_wide.py).
    int width_ = 384, heads_ = 12, cores_ = 32, slot_ = 256, slots_ = 1, capacity_ = 256, context_ = 256;
    size_t out_ = 12 * 576;      // a core's output packet in bytes
    size_t core_floats_ = 0;     // a core's place in the states buffer: padded in the slots designs
    bool cls_ = false;
    std::map<std::string, std::string> prompts_;
    xrt::device device_{0u};
    xrt::hw_context hardware_;
    xrt::kernel kernel_;
    xrt::bo instructions_, weights_;
    std::vector<Set> sets_;

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static std::vector<char> read_file(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (!file || bytes.empty()) throw std::runtime_error("cannot read " + path.string());
        return bytes;
    }

    xrt::bo buffer(size_t bytes, int argument) {
        auto bo = xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(argument));
        std::memset(bo.map<void*>(), 0, bytes);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return bo;
    }

    // Row r of the states, laid out [core][k / 8][token][8].
    template <typename T> T* row_base(T* x, int r) const {
        return x + size_t(r / kRows) * core_floats_ + (r % kRows) * 8;
    }

    void write_row(float* x, int r, int32_t id, int position) const {
        const float* w = word_ + size_t(id) * width_;
        const float* p = position_ + size_t(position) * width_;
        float* base = row_base(x, r);
        for (int g = 0; g < width_ / 8; ++g)
            for (int j = 0; j < 8; ++j)
                base[g * 64 + j] = w[g * 8 + j] + p[g * 8 + j] + type_[g * 8 + j];
    }

    void start(Set& set, const std::vector<Placed>& texts, const std::vector<std::vector<int32_t>>& ids) {
        const auto begin = now_s();
        std::array<int32_t, kMaxTokens> segment{};
        auto* x = set.x.map<float*>();
        int rows = 0;
        for (size_t k = 0; k < texts.size(); ++k) {
            const auto& text = texts[k];
            for (int t = 0; t < text.length; ++t) {
                segment[text.offset + t] = static_cast<int32_t>(2 * k + 1);
                write_row(x, text.offset + t, ids[text.index][t], t);
            }
            // The spare rows of a text's last core are zero states in their own segment (README.md, Dataflow).
            rows = (text.offset + text.length + kRows - 1) / kRows * kRows;
            for (int r = text.offset + text.length; r < rows; ++r) {
                segment[r] = static_cast<int32_t>(2 * k + 2);
                float* base = row_base(x, r);
                for (int g = 0; g < width_ / 8; ++g) std::fill(base + g * 64, base + g * 64 + 8, 0.0f);
            }
        }
        auto* mask = set.mask.map<int32_t*>();
        if (slots_ == 1) {
            std::copy(segment.begin(), segment.begin() + slot_, mask);
        } else {
            // Control elements [first layer or not][slot]: slot, flag, then the segment IDs at word 16 (bs_load).
            for (int first = 0; first < 2; ++first)
                for (int slot = 0; slot < slots_; ++slot) {
                    auto* element = mask + (first * slots_ + slot) * (kElement / 2 / sizeof(int32_t));
                    element[0] = slot;
                    element[1] = first;
                    std::copy(segment.begin(), segment.begin() + capacity_, element + 16);
                }
        }
        set.texts = texts;
        set.cores = rows / kRows;
        const auto synced = now_s();
        set.mask.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        set.x.sync(XCL_BO_SYNC_BO_TO_DEVICE, set.cores * core_floats_ * sizeof(float), 0);
        set.run.start();
        timing.prepare_s += synced - begin;
        timing.sync_s += now_s() - synced;
        ++timing.dispatches;
    }

    void finish(Set& set, float* vectors) {
        const auto begin = now_s();
        if (set.run.wait(std::chrono::milliseconds(20000)) != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("fused BERT dispatch failed");
        const auto waited = now_s();
        if (slots_ == 1) {
            for (size_t half = 0; half < 2; ++half)
                set.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, set.cores * out_, half * cores_ * out_);
        } else {
            set.x.sync(XCL_BO_SYNC_BO_FROM_DEVICE, set.cores * core_floats_ * sizeof(float), 0);
        }
        const auto synced = now_s();
        const auto* out = slots_ == 1 ? set.out.map<const float*>() : set.x.map<const float*>();
        for (const auto& text : set.texts) {
            std::array<double, kMaxWidth> sum{};
            const int rows = cls_ ? 1 : text.length;
            const size_t packet_floats = out_ / sizeof(float);
            for (int t = 0; t < rows; ++t) {
                const int r = text.offset + t;
                if (slots_ > 1) {
                    const float* base = row_base(out, r);
                    for (int g = 0; g < width_ / 8; ++g)
                        for (int j = 0; j < 8; ++j) sum[g * 8 + j] += base[g * 64 + j];
                } else if (width_ == 384) {
                    // Output packets [half][core]: tokens 4 * half .. + 3 of the core, [4][384].
                    const size_t packet = size_t(r % kRows / 4) * cores_ + r / kRows;
                    const float* state = out + packet * packet_floats + (r % 4) * width_;
                    for (int c = 0; c < width_; ++c) sum[c] += state[c];
                } else {
                    // Output packets [half][core]: the core's states in their own layout, split after one packet.
                    for (int g = 0; g < width_ / 8; ++g) {
                        const size_t at = size_t(g) * 64 + (r % kRows) * 8;
                        const size_t half = at >= packet_floats;
                        const float* state = out + (half * cores_ + r / kRows) * packet_floats + at - half * packet_floats;
                        for (int j = 0; j < 8; ++j) sum[g * 8 + j] += state[j];
                    }
                }
            }
            double norm = 0;
            for (int c = 0; c < width_; ++c) norm += sum[c] * sum[c];
            norm = std::sqrt(norm);
            if (!(norm > 0) || !std::isfinite(norm)) throw std::runtime_error("fused BERT returned an invalid state");
            float* vector = vectors + text.index * width_;
            for (int c = 0; c < width_; ++c) vector[c] = static_cast<float>(sum[c] / norm);
        }
        timing.npu_s += waited - begin;
        timing.sync_s += synced - waited;
        timing.pooling_s += now_s() - synced;
    }

    // Best-fit decreasing over lengths rounded up to whole cores.
    std::vector<std::vector<Placed>> plan(const std::vector<std::vector<int32_t>>& ids) const {
        const auto span = [&](size_t i) { return (static_cast<int>(ids[i].size()) + kRows - 1) / kRows * kRows; };
        std::vector<size_t> order(ids.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return span(a) > span(b); });
        std::vector<std::vector<Placed>> slots;
        std::vector<int> used;
        for (const size_t i : order) {
            size_t best = slots.size();
            for (size_t s = 0; s < slots.size(); ++s)
                if (used[s] + span(i) <= capacity_ && (best == slots.size() || used[s] > used[best])) best = s;
            if (best == slots.size()) {
                slots.emplace_back();
                used.push_back(0);
            }
            slots[best].push_back({i, used[best], static_cast<int>(ids[i].size())});
            used[best] += span(i);
        }
        return slots;
    }

public:
    Timing timing;

    Encoder(const std::string& pack, const std::filesystem::path& design, size_t sets = 3)
        : pack_(pack),
          tokenizer_([this] {
              const auto vocab = pack_.raw("tokenizer.vocab");
              return npue::Tokenizer::from_vocab_bytes(vocab.as<char>(), vocab.bytes);
          }()) {
        const auto directory = design / "bert_fused";
        std::ifstream file(directory / "design.json");
        if (!file) throw std::runtime_error("no fused BERT design in " + design.string());
        const auto meta = nlohmann::json::parse(file);
        const auto layers = pack_.config_int("num_layers");
        slots_ = meta.value("slots", 1);
        width_ = meta.value("width", 384);
        heads_ = static_cast<int>(pack_.config_int("num_heads"));
        if (width_ != 384) cores_ = 16, slot_ = 128, out_ = size_t(heads_) * 1152;
        capacity_ = slots_ * slot_;
        const size_t pairs = meta.at("elements_per_layer");
        if (pack_.config_string("arch") != "bert_fused_int8" || pack_.config_int("hidden") != width_ ||
            (width_ != 384 && width_ != 768 && width_ != 1024) || heads_ * 64 != (width_ == 384 ? 768 : width_) ||
            (slots_ != 1 && slots_ != 2 && slots_ != 4) ||
            capacity_ > kMaxTokens || meta.at("tokens") != capacity_ || meta.at("layers") != layers)
            throw std::runtime_error("the embedding pack disagrees with the fused BERT design");
        context_ = static_cast<int>((std::min<int64_t>)(capacity_, pack_.config_int("max_seq_len")));
        core_floats_ = slots_ == 1 ? size_t(kRows) * width_ : 2 * out_ / sizeof(float);
        const auto pooling = pack_.config_string("pooling");
        if (pooling != "mean" && pooling != "cls") throw std::runtime_error("unsupported pooling " + pooling);
        cls_ = pooling == "cls";
        const auto& word = pack_.info("embeddings.word");
        const auto& position = pack_.info("embeddings.position");
        vocab_ = word.logical_shape.at(0);
        if (word.logical_shape.at(1) != width_ || position.logical_shape.at(1) != width_ ||
            position.logical_shape.at(0) < context_ || static_cast<size_t>(vocab_) != tokenizer_.vocab_size() ||
            pack_.raw("embeddings.token_type").bytes != width_ * sizeof(float))
            throw std::runtime_error("the embedding pack has unexpected embedding tables");
        word_ = pack_.raw("embeddings.word").as<float>();
        position_ = pack_.raw("embeddings.position").as<float>();
        type_ = pack_.raw("embeddings.token_type").as<float>();
        std::string prompts;
        try {
            prompts = pack_.config_string("prompts");
        } catch (const std::exception&) {
            // A pack with no prompts key has no task prefixes.
        }
        if (!prompts.empty())
            for (const auto& [name, prefix] : nlohmann::json::parse(prompts).items())
                prompts_[name] = prefix.get<std::string>();

        const auto stream = pack_.raw("fused.weights");
        if (stream.bytes != (1 + layers * pairs) * kElement || stream.bytes != meta.at("weight_bytes"))
            throw std::runtime_error("the fused weight stream has the wrong size");
        hardware_ = xrt::hw_context(device_, device_.register_xclbin(xrt::xclbin((directory / "final.xclbin").string())));
        kernel_ = xrt::kernel(hardware_, "MLIR_AIE");
        const auto words = read_file(directory / "insts.bin");
        if (words.size() % sizeof(uint32_t)) throw std::runtime_error("invalid fused BERT instruction stream");
        instructions_ = xrt::bo(device_, words.size(), xrt::bo::flags::cacheable, kernel_.group_id(1));
        std::memcpy(instructions_.map<void*>(), words.data(), words.size());
        instructions_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        weights_ = xrt::bo(device_, stream.bytes, xrt::bo::flags::host_only, kernel_.group_id(3));
        std::memcpy(weights_.map<void*>(), stream.data, stream.bytes);
        weights_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        for (size_t s = 0; s < sets; ++s) {
            auto& set = sets_.emplace_back();
            set.mask = buffer(slots_ == 1 ? kElement : slots_ * kElement, 4);
            set.x = buffer(slots_ * cores_ * core_floats_ * sizeof(float), 5);
            set.kv = buffer(size_t(heads_) * slots_ * 8 * 4096, 6);
            set.run = xrt::run(kernel_);
            set.run.set_arg(0, 3);
            set.run.set_arg(1, instructions_);
            set.run.set_arg(2, static_cast<int>(words.size() / sizeof(uint32_t)));
            set.run.set_arg(3, weights_);
            set.run.set_arg(4, set.mask);
            set.run.set_arg(5, set.x);
            set.run.set_arg(6, set.kv);
            if (slots_ == 1) {
                set.out = buffer(2 * cores_ * out_, 7);
                set.run.set_arg(7, set.out);
            }
        }
    }

    int64_t hidden() const { return width_; }
    int64_t context() const { return context_; }

    std::vector<std::string> prompt_names() const {
        std::vector<std::string> names;
        for (const auto& entry : prompts_) names.push_back(entry.first);
        return names;
    }

    const std::string& prefix(const std::string& prompt_name) const {
        static const std::string none;
        if (prompts_.empty()) {
            if (!prompt_name.empty()) throw std::invalid_argument("unsupported prompt_name '" + prompt_name + "'");
            return none;
        }
        const auto it = prompts_.find(prompt_name);
        if (it == prompts_.end())
            throw std::invalid_argument(prompt_name.empty() ? "prompt_name is required" :
                                                              "unsupported prompt_name '" + prompt_name + "'");
        return it->second;
    }

    // Token IDs of each text with its prefix. With fits, a text over the context clears it; without, it throws.
    std::vector<std::vector<int32_t>> tokenize(const std::vector<std::string>& texts, const std::string& prefix,
                                               bool* fits = nullptr) const {
        std::vector<std::vector<int32_t>> ids;
        ids.reserve(texts.size());
        for (size_t i = 0; i < texts.size(); ++i) {
            auto encoded = tokenizer_.encode(prefix.empty() ? texts[i] : prefix + texts[i], context_);
            if (encoded.truncated) {
                if (!fits) throw npue::InputTooLong(i, encoded.n_tokens_full, context_);
                *fits = false;
            }
            encoded.input_ids.resize(encoded.n_tokens);
            ids.push_back(std::move(encoded.input_ids));
        }
        return ids;
    }

    // Unit vectors [ids.size()][hidden()] of token sequences of 1 to context() valid IDs each.
    std::vector<float> embed(const std::vector<std::vector<int32_t>>& ids, int64_t* tokens = nullptr) {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i].size() > static_cast<size_t>(context_)) throw npue::InputTooLong(i, ids[i].size(), context_);
            if (ids[i].empty() || std::any_of(ids[i].begin(), ids[i].end(),
                                              [this](int32_t id) { return id < 0 || id >= vocab_; }))
                throw std::invalid_argument("input " + std::to_string(i) + " must contain valid model token IDs");
            if (tokens) *tokens += static_cast<int64_t>(ids[i].size());
        }
        timing = {};
        std::vector<float> vectors(ids.size() * width_);
        std::deque<Set*> running;
        size_t next = 0;
        for (const auto& slot : plan(ids)) {
            if (running.size() == sets_.size()) {
                finish(*running.front(), vectors.data());
                running.pop_front();
            }
            auto& set = sets_[next++ % sets_.size()];
            start(set, slot, ids);
            running.push_back(&set);
        }
        for (auto* set : running) finish(*set, vectors.data());
        return vectors;
    }
};

}  // namespace npue::fused
