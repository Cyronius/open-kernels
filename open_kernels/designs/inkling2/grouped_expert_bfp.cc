// Grouped expert projections on the bfp16 matrix multiply (compact_decode.py, bfp=True): one weight frame of the
// shared pool (96 outputs x 32 inputs, IQ4_NL codes or Q8_0 codes, one BF16 scale an output) against BLOCK_ROWS
// token rows held as a bfp16 A tile, fp32 sums.
//
// The pool's 8 x 8 code blocks are input-major (the int8 multiply's B operand); the bfp16 multiply wants each
// output's eight inputs together with one exponent. So a frame is converted in L1 first: the codes' values times
// the scale's 8-bit mantissa, rounded to 8 bits, transposed, with the scale's exponent as the block exponent.
// A scale s = (128 + f) / 128 * 2^(e - 127) and a value v give q = round(v * (128 + f) / 256) and the bfp16
// exponent byte e + 7 (a block decodes q * 2^(x - 133)). The product is A x B^T of mm_bfp_acc.cc.
#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef BLOCK_ROWS
#define BLOCK_ROWS 64
#endif
#ifndef IQ4_WEIGHTS
#define IQ4_WEIGHTS 1
#endif
#ifndef SPLIT_SCALE
#define SPLIT_SCALE 0
#endif
#ifndef EXPERT_BFP_SKIP
#define EXPERT_BFP_SKIP 0
#endif
#define DIM_M BLOCK_ROWS
#define DIM_K 32
#define DIM_N 96
#include "../gemm_bfp16/mm_bfp_acc.cc"
#include "iq4_lut.h"

namespace {
constexpr unsigned rows = DIM_M, outputs = DIM_N, inputs = DIM_K;
constexpr unsigned tile_bytes = outputs * (inputs / 8) * 9;

// 64 bytes as 8 x 8, transposed: a perfect shuffle rotates the six index bits by one, three of them by three.
__attribute__((always_inline)) inline aie::vector<int8_t, 64> transpose8(aie::vector<int8_t, 64> v) {
#pragma clang loop unroll(full)
    for (unsigned pass = 0; pass < 3; ++pass) {
        const auto z = aie::interleave_zip(v.extract<32>(0), v.extract<32>(1), 1);
        v = aie::concat(z.first, z.second);
    }
    return v;
}

alignas(64) uint8_t converted[tile_bytes + 64];
// Per output octet: the scale mantissa's low seven bits and 64 (the implicit one, in two halves), both with the
// scale's sign and zero for a zero scale, replicated over the octet's eight inputs as the factors of its 8 x 8
// code blocks; and the bfp16 exponent bytes.
alignas(64) int8_t mantissa[outputs / 8][64], half[outputs / 8][64];
alignas(64) int8_t exponent[outputs];

// Timing builds only (the tiles are then wrong): EXPERT_CONV_ABL bit 0 leaves the transpose out, bit 1 the
// lookup, bit 2 the scale multiply.
#ifndef EXPERT_CONV_ABL
#define EXPERT_CONV_ABL 0
#endif

__attribute__((noinline)) void convert(const uint8_t* __restrict weights, const int16_t* lut0, const int16_t* lut1) {
    const auto* bits = reinterpret_cast<const int16_t*>(weights);
    const auto* codes = weights + outputs * (1 + SPLIT_SCALE) * sizeof(int16_t);
#pragma clang loop unroll(full)
    for (unsigned at = 0; at < outputs; at += 32) {
        const auto scale = aie::load_v<32>(bits + at);
        const auto negative = aie::lt(scale, aie::zeros<int16_t, 32>());
        const auto magnitude = aie::bit_and(scale, aie::broadcast<int16_t, 32>(0x7fff));
        const auto zero = aie::eq(magnitude, aie::zeros<int16_t, 32>());
        const auto fraction = aie::bit_and(scale, aie::broadcast<int16_t, 32>(0x7f));
        const auto biased = aie::downshift(magnitude, 7);
        const auto plus = aie::add(biased, aie::broadcast<int16_t, 32>(7));
        auto f = fraction;
        auto h = aie::broadcast<int16_t, 32>(64);
        f = aie::select(f, aie::sub(aie::zeros<int16_t, 32>(), f), negative);
        h = aie::select(h, aie::broadcast<int16_t, 32>(-64), negative);
        f = aie::select(f, aie::zeros<int16_t, 32>(), zero);
        h = aie::select(h, aie::zeros<int16_t, 32>(), zero);
        aie::store_v(exponent + at, plus.pack());
        // A block is [input][output]: an octet's eight factors, eight times. Once a frame, not once a block.
#pragma clang loop unroll(full)
        for (unsigned octet = 0; octet < 4; ++octet) {
            aie::store_v(mantissa[at / 8 + octet], f.extract<8>(octet).grow_replicate<64>().pack());
            aie::store_v(half[at / 8 + octet], h.extract<8>(octet).grow_replicate<64>().pack());
        }
    }
#if IQ4_WEIGHTS
    const Iq4Decode lookup(lut0, lut1);
#else
    (void)lut0;
    (void)lut1;
#endif
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(reinterpret_cast<bfp16ebs8*>(converted));
    AIE_LOOP_MIN_ITERATION_COUNT(6)
    for (unsigned pair = 0; pair < outputs / 16; ++pair)
        for (unsigned block = 0; block < inputs / 8; ++block)
#pragma clang loop unroll(full)
            for (unsigned side = 0; side < 2; ++side) {
                const unsigned col = 2 * pair + side;
                const unsigned index = col * (inputs / 8) + block;
#if IQ4_WEIGHTS && !(EXPERT_CONV_ABL & 2)
                const aie::vector<int8_t, 64> v = lookup(codes + index * 32);
#elif IQ4_WEIGHTS
                const aie::vector<int8_t, 64> v = aie::load_v<64>(reinterpret_cast<const int8_t*>(codes) + index * 32);
#else
                const aie::vector<int8_t, 64> v = aie::load_v<64>(reinterpret_cast<const int8_t*>(codes) + index * 64);
#endif
#if EXPERT_CONV_ABL & 4
                const aie::vector<int8_t, 64> scaled = v;
#else
                const aie::vector<int8_t, 64> f = aie::load_v<64>(mantissa[col]);
                const aie::vector<int8_t, 64> h = aie::load_v<64>(half[col]);
                auto product = aie::mul(v, f);
                product = aie::mac(product, v, h);
                product = aie::mac(product, v, h);
                const aie::vector<int8_t, 64> scaled = product.to_vector<int8_t>(8);
#endif
                v64bfp16ebs8 tile;
#if EXPERT_CONV_ABL & 1
                tile.mantissa = scaled;
#else
                tile.mantissa = transpose8(scaled);
#endif
                tile.exponent = *reinterpret_cast<const v8int8*>(exponent + col * 8);
                out << aie::block_vector<bfp16ebs8, 64>(tile);
            }
}
}  // namespace

extern "C" void inkling_block_expert_bfp(const uint8_t* __restrict activations, const uint8_t* __restrict weights,
                                         const int16_t* lut0, const int16_t* lut1, float* __restrict y,
                                         int32_t first) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    // Timing builds only: EXPERT_BFP_SKIP bit 0 leaves the conversion out, bit 1 the multiply (the sums are then
    // wrong).
#if !(EXPERT_BFP_SKIP & 1)
    convert(weights, lut0, lut1);
#endif
#if !(EXPERT_BFP_SKIP & 2)
    const auto* a = reinterpret_cast<const bfp16ebs8*>(activations);
    const auto* b = reinterpret_cast<const bfp16ebs8*>(converted);
    if (first) mm_paired<true>(a, b, y);
    else mm_paired<false>(a, b, y);
#endif
}
