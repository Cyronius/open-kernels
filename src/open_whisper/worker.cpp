#include "encoder.hpp"
#include "decoder.hpp"
#include "frontend.hpp"
#include "generation_hf.hpp"
#include "nlohmann/json.hpp"
#include "open_qwen36/gguf_file.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>
#include <numeric>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int vocab = 51866, padded_vocab = 51872, window = 480000;
float bf16(float value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    word = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000u;
    std::memcpy(&value, &word, sizeof(word));
    return value;
}

nlohmann::json transcribe(ow::Encoder& encoder, ow::Decoder& decoder,
        const ow::Frontend& frontend, const whisper_hf::GenerationConfig& config, const std::vector<int16_t>& pcm,
        const std::string& language) {
    using Clock = std::chrono::steady_clock;
    auto seconds = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    encoder.timers = {};
    decoder.timers = {};
    double mel_seconds = 0, gather_seconds = 0, token_seconds = 0;
    int windows = 0;
    int lang = language == "auto" ? -1 : config.lang_to_id.at("<|" + language + "|>");
    const auto lang_ids = config.lang_ids();
    whisper_hf::WhisperTimestampProcessor timestamps(config.no_timestamps_token_id, config.eos_token_id,
        config.has_max_initial_timestamp_index, config.max_initial_timestamp_index);
    std::vector<float> logits(padded_vocab);
    std::vector<int> text;
    auto segments = nlohmann::json::array();
    auto step = [&](int id) {
        decoder.step(id, logits.data());
        for (int i = 0; i < vocab; ++i) logits[i] = bf16(logits[i]);
    };
    for (size_t offset = 0; offset < pcm.size();) {
        const int count = static_cast<int>(std::min<size_t>(window, pcm.size() - offset));
        ++windows;
        auto start = Clock::now();
        auto mel = frontend.log_mel(pcm.data() + offset, count);
        for (auto& value : mel) value = bf16(value);
        mel_seconds += seconds(start);
        encoder.encode(mel.data());
        start = Clock::now();
        decoder.set_encoder_output(encoder.xkv().data());
        decoder.clear_context();
        gather_seconds += seconds(start);
        start = Clock::now();
        step(config.decoder_start_token_id);
        if (lang < 0) lang = whisper_hf::detect_language(logits, lang_ids, vocab);
        step(lang);
        step(config.task_to_id.at("transcribe"));
        std::vector<int> generated;
        for (int pos = 3; pos < config.max_length; ++pos) {
            whisper_hf::apply_suppress_tokens_at_begin(logits, config.begin_suppress_tokens, generated.empty(), vocab);
            whisper_hf::apply_suppress_tokens(logits, config.suppress_tokens, vocab);
            timestamps.apply(logits, generated, vocab);
            const int token = whisper_hf::argmax(logits, vocab);
            generated.push_back(token);
            if (token == config.eos_token_id || pos + 1 == config.max_length) break;
            step(token);
        }
        token_seconds += seconds(start);
        // A trace preserves timestamp tokens and window boundaries for offline
        // drafter comparisons. Ordinary requests do not log token sequences.
        if (const char* trace = std::getenv("PHLEGM_WHISPER_TRACE_TOKENS"); trace && std::string(trace) == "1") {
            std::cerr << "whisper_decode_tokens";
            for (int token : generated) std::cerr << ' ' << token;
            std::cerr << '\n';
        }
        int advance = count;
        size_t keep = generated.size();
        if (offset + count < pcm.size()) {
            int seek = whisper_hf::compute_segment_offset_samples(generated, config.timestamp_begin(), config.eos_token_id, count);
            if (seek > 0 && seek < count) {
                advance = seek;
                // Only closed segments precede the overlap with the next window.
                for (size_t i = 1; i < generated.size(); ++i)
                    if (generated[i-1] >= config.timestamp_begin() && generated[i] >= config.timestamp_begin()) keep = i;
            }
        }
        size_t begin_sample = offset, begin_token = text.size();
        auto finish_segment = [&](size_t end_sample) {
            if (text.size() > begin_token) {
                segments.push_back({{"begin_sample", begin_sample}, {"end_sample", end_sample},
                                    {"begin_token", begin_token}, {"end_token", text.size()}});
            }
            begin_token = text.size();
            begin_sample = end_sample;
        };
        for (size_t i = 0; i < keep; ++i) {
            const int id = generated[i];
            if (id < config.eos_token_id) text.push_back(id);
            else if (id >= config.timestamp_begin()) {
                const int sample = std::min(advance, (id - config.timestamp_begin()) * 320);
                finish_segment(offset + sample);
            }
        }
        finish_segment(offset + advance);
        offset += advance;
    }
    const auto& e = encoder.timers;
    const auto& d = decoder.timers;
    std::cerr << "whisper windows=" << windows << " mel_s=" << mel_seconds
        << " encoder_s=" << e.total << " im2col_s=" << e.im2col << " bf16_s=" << e.bf16
        << " norm_s=" << e.layer_norm << " gelu_s=" << e.gelu << " bias_s=" << e.bias
        << " residual_s=" << e.residual << " attention_s=" << e.attention
        << " gemm_in_s=" << e.npu_in << " gemm_dispatch_s=" << std::accumulate(std::begin(e.npu_disp_op), std::end(e.npu_disp_op), 0.0)
        << " gemm_out_s=" << e.npu_out << " gather_s=" << gather_seconds
        << " decoder_s=" << token_seconds << " decoder_steps=" << d.steps
        << " decoder_linear_s=" << d.linear << " decoder_attention_s=" << d.attention << '\n';
    return {{"tokens", std::move(text)}, {"segments", std::move(segments)}};
}
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: phlegm-whisper-worker MODEL_DIR KERNEL_DIR\n"; return 2; }
    try {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        const std::string dir(argv[1]);
        auto config = whisper_hf::GenerationConfig::load(dir);
        config.validate(vocab);
        if (config.max_length != 448) throw std::runtime_error("Whisper Turbo requires 448 decoder positions");
        open_qwen36::GgufFile gguf(dir + "/model.gguf");
        ow::Frontend frontend(gguf);
        auto decoder = ow::Decoder::from_gguf(gguf);
        gguf.drop_pages();
        ow::Encoder encoder(dir, argv[2]);
        std::cout << "PHLEGM_READY" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            size_t count;
            std::string language, extra;
            std::istringstream header(line);
            if (!(header >> count >> language) || (header >> extra) || !count || count > 16000 * 3600)
                throw std::runtime_error("invalid Whisper worker frame");
            std::vector<int16_t> pcm(count);
            if (!std::cin.read(reinterpret_cast<char*>(pcm.data()), pcm.size() * sizeof(int16_t)))
                throw std::runtime_error("truncated Whisper worker frame");
            auto result = transcribe(encoder, decoder, frontend, config, pcm, language);
            std::cout << "PHLEGM_RESULT " << result.dump() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        std::cout << "PHLEGM_ERROR " << e.what() << std::endl;
        return 1;
    }
}
