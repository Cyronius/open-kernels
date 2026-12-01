// Token `tok`'s K-wide bf16 activation into the table of its pair (gptoss/gx_rows.h).
#include "lm_head_q8.h"
#include "../gptoss/gx_rows.h"

extern "C" {
void lm_head_prep2(const bfloat16 *__restrict x, uint8_t *__restrict tab, int tok) {
#if LMHEAD_ROWS == 4
  const unsigned token = (unsigned)tok;
  gx_prep2_tok<false>(x, tab + (token / 2) * gx_tab2_bytes(kK), kK, token % 2, 0, kK / 32);
#else
  gx_prep2_tok<false>(x, tab, kK, (unsigned)tok, 0, kK / 32);
#endif
}
}
