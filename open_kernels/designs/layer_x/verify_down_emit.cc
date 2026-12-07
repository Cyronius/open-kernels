#include "gemv_q4.h"

extern "C" void verify_down_emit(const float *__restrict partial, float *__restrict y0,
                                 float *__restrict y1, int32_t band) {
  const float *band_out = partial + band * 4 * kRows;
  for (unsigned i = 0; i < 2 * kRows; i += kRows) {
    aie::store_v(y0 + i, aie::load_v<kRows>(band_out + i));
    aie::store_v(y1 + i, aie::load_v<kRows>(band_out + 2 * kRows + i));
  }
}
