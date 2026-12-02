#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <array>
#include <utility>
#include "open_qwen36/gguf_file.hpp"

namespace ow {
// A Whisper Turbo encoder window from mono 16 kHz PCM, [128, 3000].
class Frontend {
public:
    explicit Frontend(const open_qwen36::GgufFile& gguf);
    std::vector<float> log_mel(const int16_t* pcm, size_t length) const;
private:
    std::vector<float> real_, imag_;
    std::array<std::vector<std::pair<int, float>>, 128> filters_;
};
}
