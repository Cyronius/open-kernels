// One whole 8-token block of this core's kv head (attn_kvbfp.h).
#include "attn_kvbfp.h"
extern "C" {
void attn_bfpw(const uint8_t *__restrict e, const uint8_t *__restrict qa, float *__restrict oacc, float *__restrict ml,
               int32_t *__restrict pb, int h0) {
  (void)pb;
  (void)h0;
#if !ATTN_NULL
  kvb_block(e, 8, qa, oacc, ml);
#endif
}
}
