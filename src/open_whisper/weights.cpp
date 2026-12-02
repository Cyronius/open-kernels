//===- weights.cpp -------------------------------------------*- C++ -*-===//
// open_whisper -- see weights.hpp. SPDX-License-Identifier: MIT
#include "weights.hpp"
#include "tensor.hpp"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"
#include "open_qwen36/gguf_file.hpp"

namespace ow {

uint16_t bf16_rne(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return static_cast<uint16_t>(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFFu);
}

// Ported with attribution from NpuEmbeddings' src/open_npue/npue_pack.cpp
// (anonymous-namespace `tile_b`, matching npu_offload/gemm_rtp/npue.py's
// tile_b(order="k,n")). See weights.hpp.
std::vector<uint16_t> tile_b(const float *mat, int64_t K, int64_t N, int64_t tk,
                             int64_t tn, int64_t mac_s, int64_t mac_t) {
  if (K % tk || N % tn)
    throw std::runtime_error("tile_b: [" + std::to_string(K) + "," +
                             std::to_string(N) + "] does not tile into (" +
                             std::to_string(tk) + "," + std::to_string(tn) + ")");
  if (tk % mac_s || tn % mac_t)
    throw std::runtime_error("tile_b: tile (" + std::to_string(tk) + "," +
                             std::to_string(tn) + ") not divisible by mac (" +
                             std::to_string(mac_s) + "," + std::to_string(mac_t) + ")");
  const int64_t kb_n = K / tk, nb_n = N / tn;
  std::vector<uint16_t> out(static_cast<size_t>(K) * static_cast<size_t>(N));
  size_t w = 0;
  for (int64_t kb = 0; kb < kb_n; ++kb)
    for (int64_t nb = 0; nb < nb_n; ++nb)
      for (int64_t si = 0; si < tk / mac_s; ++si)
        for (int64_t ti = 0; ti < tn / mac_t; ++ti)
          for (int64_t s = 0; s < mac_s; ++s)
            for (int64_t t = 0; t < mac_t; ++t) {
              const int64_t r = kb * tk + si * mac_s + s;
              const int64_t c = nb * tn + ti * mac_t + t;
              out[w++] = bf16_rne(mat[r * N + c]);
            }
  return out;
}

namespace {

// ggml stores a matmul weight [in, out] with `in` fastest; GgufFile::f32()
// returns it as HF-natural row-major [out, in]. The encoder's B operand is
// W^T = [in, out], so transpose; the host decoder keeps [out, in] as-is.
std::vector<float> transpose_2d(const std::vector<float>& flat, int64_t rows, int64_t cols) {
  if (static_cast<int64_t>(flat.size()) != rows * cols)
    throw std::runtime_error("whisper gguf: expected " + std::to_string(rows * cols) +
                             " values, got " + std::to_string(flat.size()));
  std::vector<float> out(static_cast<size_t>(rows * cols));
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c)
      out[static_cast<size_t>(c * rows + r)] = flat[static_cast<size_t>(r * cols + c)];
  return out;
}

// The conv stem: ggml [kernel=3, C_in, C_out] (kernel fastest) -> the
// container's im2col operand [3*C_in, C_out] with K tap-major
// (K = tap * C_in + channel), exactly conv_b() in q4nx-build/open_whisper.py.
std::vector<float> conv_operand(const std::vector<float>& flat, int64_t C_in, int64_t C_out) {
  std::vector<float> out(static_cast<size_t>(3 * C_in * C_out));
  for (int64_t o = 0; o < C_out; ++o)
    for (int64_t c = 0; c < C_in; ++c)
      for (int64_t k = 0; k < 3; ++k)
        out[static_cast<size_t>((k * C_in + c) * C_out + o)] =
            flat[static_cast<size_t>(k + 3 * c + 3 * C_in * o)];
  return out;
}

// One [IN, OUT] tileable B operand from a gguf matmul weight.
std::vector<float> matmul_B(const open_qwen36::GgufFile& gf, const std::string& name,
                            int64_t IN, int64_t OUT) {
  return transpose_2d(tensor_f32(gf, name, {IN, OUT}), OUT, IN);
}

// qkv / xkv: `names` matrices of [IN, OUT] B operands concatenated along OUT.
std::vector<float> fused_B(const open_qwen36::GgufFile& gf, const std::vector<std::string>& names,
                           int64_t IN, int64_t OUT) {
  const int64_t N = OUT * static_cast<int64_t>(names.size());
  std::vector<float> out(static_cast<size_t>(IN * N));
  int64_t col = 0;
  for (const auto& n : names) {
    const std::vector<float> t = matmul_B(gf, n, IN, OUT);
    for (int64_t r = 0; r < IN; ++r)
      for (int64_t c = 0; c < OUT; ++c)
        out[static_cast<size_t>(r * N + col + c)] = t[static_cast<size_t>(r * OUT + c)];
    col += OUT;
  }
  return out;
}

// A fused bias: `names` give the non-zero halves; the rest are zeros. Each entry
// is [OUT] and the result is [names.size() * OUT]. `zeros` marks a name that is
// an implicit all-zero vector (qkv's k third, xkv's k half).
std::vector<float> fused_bias(const open_qwen36::GgufFile& gf,
                              const std::vector<std::pair<std::string, bool>>& names,
                              int64_t OUT) {
  std::vector<float> out(static_cast<size_t>(OUT * names.size()), 0.0f);
  int64_t col = 0;
  for (const auto& [n, is_zero] : names) {
    if (!is_zero) {
      const std::vector<float> b = gf.f32(n);
      if (static_cast<int64_t>(b.size()) != OUT)
        throw std::runtime_error("whisper gguf: bias '" + n + "' is " +
                                 std::to_string(b.size()) + ", expected " + std::to_string(OUT));
      for (int64_t i = 0; i < OUT; ++i) out[static_cast<size_t>(col + i)] = b[static_cast<size_t>(i)];
    }
    col += OUT;
  }
  return out;
}

int64_t gguf_dim(const open_qwen36::GgufFile& gf, const char* key) {
  if (!gf.kv_has(key))
    throw std::runtime_error(std::string("whisper GGUF: missing metadata '") + key + "'");
  return static_cast<int64_t>(gf.kv_u64(key));
}

}  // namespace

Weights Weights::from_gguf(const open_qwen36::GgufFile& gf, int64_t tile_k, int64_t tile_n,
                           int64_t mac_s, int64_t mac_t) {
  // Geometry from the GGUF's own metadata -- refuse anything but
  // whisper-large-v3-turbo's shape, the only one the kernel set serves.
  auto eq = [&](const char* key, int64_t want) {
    const int64_t got = gguf_dim(gf, key);
    if (got != want)
      throw std::runtime_error(std::string("whisper GGUF: '") + key + "' is " +
                               std::to_string(got) + ", this engine only implements " +
                               std::to_string(want));
  };
  eq("stt.whisper.encoder.d_model", Geometry::d_model);
  eq("stt.whisper.encoder.n_layers", Geometry::n_enc);
  eq("stt.whisper.encoder.n_heads", Geometry::n_heads);
  eq("stt.whisper.encoder.ffn_dim", Geometry::ffn);
  eq("stt.whisper.encoder.num_mel_bins", Geometry::n_mel);
  eq("stt.whisper.decoder.d_model", Geometry::d_model);
  eq("stt.whisper.decoder.n_layers", Geometry::n_dec);

  Weights w(tile_k, tile_n, mac_s, mac_t);
  const int64_t D = Geometry::d_model, FFN = Geometry::ffn;
  const int64_t NDEC = Geometry::n_dec;

  auto tile = [&](const std::vector<float>& B, int64_t K, int64_t N) {
    return tile_b(B.data(), K, N, tile_k, tile_n, mac_s, mac_t);
  };

  w.conv1_B = tile(conv_operand(tensor_f32(gf, "enc.conv.0.weight", {3, Geometry::n_mel, D}), Geometry::n_mel, D),
                   3 * Geometry::n_mel, D);
  w.conv1_bias = tensor_f32(gf, "enc.conv.0.bias", {D});
  w.conv2_B = tile(conv_operand(tensor_f32(gf, "enc.conv.1.weight", {3, D, D}), D, D), 3 * D, D);
  w.conv2_bias = tensor_f32(gf, "enc.conv.1.bias", {D});
  w.pos = tensor_f32(gf, "enc.pos_emb.weight", {D, Geometry::max_src_pos});          // ggml [d, pos] -> [pos, d] already
  w.ln_w = tensor_f32(gf, "enc.final_norm.weight", {D});
  w.ln_b = tensor_f32(gf, "enc.final_norm.bias", {D});

  w.layers.resize(static_cast<size_t>(Geometry::n_enc));
  for (int64_t i = 0; i < Geometry::n_enc; ++i) {
    auto& L = w.layers[static_cast<size_t>(i)];
    const std::string p = "enc.blocks." + std::to_string(i) + ".";
    L.qkv_B = tile(fused_B(gf, {p + "attn.q.weight", p + "attn.k.weight", p + "attn.v.weight"},
                           D, D),
                   D, 3 * D);
    L.qkv_bias = fused_bias(gf, {{p + "attn.q.bias", false}, {"", true}, {p + "attn.v.bias", false}}, D);
    L.o_B = tile(matmul_B(gf, p + "attn.out.weight", D, D), D, D);
    L.o_bias = tensor_f32(gf, p + "attn.out.bias", {D});
    L.fc1_B = tile(matmul_B(gf, p + "ffn.fc1.weight", D, FFN), D, FFN);
    L.fc1_bias = tensor_f32(gf, p + "ffn.fc1.bias", {FFN});
    L.fc2_B = tile(matmul_B(gf, p + "ffn.fc2.weight", FFN, D), FFN, D);
    L.fc2_bias = tensor_f32(gf, p + "ffn.fc2.bias", {D});
    L.ln1_w = tensor_f32(gf, p + "norm_attn.weight", {D});
    L.ln1_b = tensor_f32(gf, p + "norm_attn.bias", {D});
    L.ln2_w = tensor_f32(gf, p + "norm_ffn.weight", {D});
    L.ln2_b = tensor_f32(gf, p + "norm_ffn.bias", {D});
  }

  std::vector<std::string> xnames;
  std::vector<std::pair<std::string, bool>> xbias;
  for (int64_t l = 0; l < NDEC; ++l) {
    const std::string p = "dec.blocks." + std::to_string(l) + ".";
    xnames.push_back(p + "cross_attn.k.weight");
    xnames.push_back(p + "cross_attn.v.weight");
    xbias.emplace_back("", true);
    xbias.emplace_back(p + "cross_attn.v.bias", false);
  }
  w.xkv_B = tile(fused_B(gf, xnames, D, D), D, 2 * NDEC * D);
  w.xkv_bias = fused_bias(gf, xbias, D);

  return w;
}

}  // namespace ow
