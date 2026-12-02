#include "frontend.hpp"
#include "host_ops.hpp"
#include "tensor.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ow {
namespace {
constexpr int fft = 400, bins = fft / 2 + 1, bands = 128, frames = 3000;
constexpr double pi = 3.14159265358979323846;

}
Frontend::Frontend(const open_qwen36::GgufFile& gguf) : real_(bins * fft), imag_(bins * fft) {
    const auto hann = tensor_f32(gguf, "frontend.window", {fft});
    const auto mel = tensor_f32(gguf, "frontend.mel_filterbank", {bins, bands});
    for (int k = 0; k < bins; ++k) {
        for (int n = 0; n < fft; ++n) {
            const double phase = 2 * pi * k * n / fft;
            real_[k * fft + n] = float(hann[n] * std::cos(phase));
            imag_[k * fft + n] = float(hann[n] * std::sin(phase));
        }
        for (int m = 0; m < bands; ++m) {
            const float weight = mel[m * bins + k];
            if (weight != 0) filters_[m].emplace_back(k, weight);
        }
    }
}

std::vector<float> Frontend::log_mel(const int16_t* pcm, size_t length) const {
    if (!length || length > 480000) throw std::invalid_argument("invalid Whisper window length");
    std::vector<float> mel(bands * frames, -10.f);
    const int active = std::min(frames, (int(length) + fft/2 + 159) / 160);
    #pragma omp parallel for num_threads(ow::omp_threads())
    for (int t = 0; t < active; ++t) {
        float frame[fft], power[bins];
        for (int n = 0; n < fft; ++n) {
            int idx = std::abs(t * 160 + n - fft/2);
            if (idx >= 480000) idx = 959998 - idx;
            frame[n] = size_t(idx) < length ? pcm[idx] / 32768.f : 0.f;
        }
        for (int k = 0; k < bins; ++k) {
            float r = 0, i = 0;
            for (int n = 0; n < fft; ++n) {
                r += frame[n] * real_[k * fft + n];
                i += frame[n] * imag_[k * fft + n];
            }
            power[k] = r*r + i*i;
        }
        for (int m = 0; m < bands; ++m) {
            float energy = 0;
            for (const auto& [k, weight] : filters_[m]) energy += weight * power[k];
            mel[m * frames + t] = std::log10(std::max(1e-10f, energy));
        }
    }
    const float floor = *std::max_element(mel.begin(), mel.end()) - 8.f;
    for (float& value : mel) value = (std::max(value, floor) + 4.f) / 4.f;
    return mel;
}
}
