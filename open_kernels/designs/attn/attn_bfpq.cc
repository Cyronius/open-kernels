#include "attn_kvbfp.h"
extern "C" {
void attn_bfpq(const float *__restrict qe, const bfloat16 *__restrict qn, const float *__restrict cs, uint8_t *__restrict qa,
               int e, int h0) {
  kvb_q_impl(qe, qn, cs, qa, e, h0);
}
}
