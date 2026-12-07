#include "gemv_q4.h"

extern "C" {

// The pool is streamed in K pieces, but each output keeps the ordinary
// GEMV's accumulator and chunk order. Row permutation happens only at the
// last chunk of the complete band, as in gemv_q4_pool_group_rt.
void verify_down_tile(const uint8_t *__restrict weight, const uint8_t *__restrict tab0,
                      const uint8_t *__restrict tab1, float *__restrict partial,
                      int32_t segment, int32_t band, int32_t group) {
  static_assert(kPerCall == 1 && VERIFY_DOWN_K % kTileK == 0);
  const unsigned kt = static_cast<unsigned>(group) / 2;
  const unsigned half = static_cast<unsigned>(group) % 2;
  const bool first = segment == 0 && kt == 0;
  const bool last = segment == VERIFY_DOWN_SEGMENTS - 1 && kt == VERIFY_DOWN_K / kTileK - 1;
  float *band_out = partial + band * 4 * kRows + half * kRows;
  gemv_q4_tile(weight, tab0, VERIFY_DOWN_K, kt, first, last, band_out);
  gemv_q4_tile(weight, tab1, VERIFY_DOWN_K, kt, first, last, band_out + 2 * kRows);
}

}
