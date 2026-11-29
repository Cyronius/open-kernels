#pragma once
// Width-384 post-norm BERT (MiniLM-L6, BGE-small geometry: 12 heads of 32, FFN 1536, erf GELU), eight
// token rows per core: a dispatch carries one 256-token slot on 32 cores (core c holds tokens 8c .. 8c + 7).
// Attention masks come from per-token segment IDs (0 = padding), so any set of texts can share the slot.
// The broadcast runs on two streams of 4096-byte elements (bert_design.py): weight packets in pairs, a
// LayerNorm's parameters, or for attention the K and V of four cores on each stream.
//
// Activations are [k/8][t][8]: 8-channel chunks of the 8 tokens (64 values a chunk), the A or C layout of
// an 8 x 8 x 8 matrix product.
#include "vecmath.h"
// Broadcast schedule (bert_design.py): kPreamble element pairs a dispatch (bf_pre), kSteps a layer
// (bf_step). A head's K and V take kHeadBytes of a core's output packet (project, attend).
static constexpr int kPreamble=26,kSteps=338,kHeadBytes=576;
using acc64i = aie::accum<acc32,64>;
using acc64f = aie::accum<accfloat,64>;
using bf64 = aie::vector<bfloat16,64>;
static inline v64bfp16ebs8 bfp64(const acc64f &a) { return ::to_v64bfp16ebs8((v64accfloat)a); }
static inline acc64f ups64(bf64 v) { acc64f a; a.from_vector(v); return a; }
// 8 per-token values -> [t][8]; 8 per-channel values -> [t][8] (the same 8 for every token).
static inline aie::vector<float,64> rows8(const float *p) {
  return aie::concat(aie::concat(aie::broadcast<float,8>(p[0]),aie::broadcast<float,8>(p[1]),
                                 aie::broadcast<float,8>(p[2]),aie::broadcast<float,8>(p[3])),
                     aie::concat(aie::broadcast<float,8>(p[4]),aie::broadcast<float,8>(p[5]),
                                 aie::broadcast<float,8>(p[6]),aie::broadcast<float,8>(p[7])));
}
static inline aie::vector<float,64> rep8(const float *p) {
  const auto v=aie::load_v<8>(p);
  return aie::concat(aie::concat(v,v,v,v),aie::concat(v,v,v,v));
}
// bfp16 operands kept in memory as their two parts: 64 mantissa bytes, 8 exponent bytes.
static inline void store_bfp(int8 *m,uint32 *e,const v64bfp16ebs8 &b) {
  aie::store_v(m,aie::vector<int8,64>(b.mantissa));
  const v2int32 x=(v2int32)b.exponent;
  e[0]=x[0];e[1]=x[1];
}
static inline v64bfp16ebs8 load_bfp(const int8 *m,const uint32 *e) {
  v64bfp16ebs8 b;
  b.mantissa=aie::load_v<64>(m);
  const v2int32 x={(int)e[0],(int)e[1]};
  b.exponent=(v8int8)x;
  return b;
}

// Activation codes for the projections: a token's values as 16-bit codes c = round-half-even(x / 2^e) in
// two int8 digits, c = 256 hi + lo. A chunk is 128 bytes, [hi][t][8] then [lo][t][8]: each half is an A
// operand of mac_8x8_8x8. q may be a itself (bf16 values, replaced by their codes). pat gets the tokens'
// epilogue patterns, int32 [lo, hi][t][8]: the bits of 1.5 * 2^(23 + e) and of 1.5 * 2^(31 + e) (project).
//
// The scale: m = max |x| over the token (exact: integer max of the sign-cleared bits), floored at 1e-5,
// gives e = exponent(m) - 14, plus 1 when m's mantissa would round past 32512. x + 1.5 * 2^(23 + e) in
// fp32 rounds at 2^e, and its bits minus the constant's are c. hi rounds c / 256 half to even; the rest,
// c - 256 hi in [-128, 128], saturates at 127 (a tie loses one code step).
template <typename T>
static inline void quant_codes(const T *a,int8 *q,acc64f mf,acc64i mi) {
  AIE_LOOP_MIN_ITERATION_COUNT(48)
  for(int kb=0;kb<48;++kb) {
    acc64f x;
    x.from_vector(aie::load_v<64>(a+kb*64));
    const acc64i c(::sub((v64acc32)aie::add(x,mf).template cast_to<acc32>(),(v64acc32)mi));
    const aie::vector<int8,64> hi=c.template to_vector<int8>(8);
    acc64i h;
    h.from_vector(hi,8);
    aie::store_v(q+kb*128,hi);
    aie::store_v(q+kb*128+64,acc64i(::sub((v64acc32)c,(v64acc32)h)).template to_vector<int8>());
  }
}
inline __attribute__((noinline)) void quant(const void *a,int8 *q,int32 *pat,int isbf) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  alignas(64) int32 tmp[64];
  if(isbf) {
    aie::vector<int16,64> mx=aie::zeros<int16,64>();
    AIE_LOOP_MIN_ITERATION_COUNT(48)
    for(int kb=0;kb<48;++kb) mx=aie::max(mx,aie::bit_and((int16)0x7fff,aie::load_v<64>((const int16*)a+kb*64)));
    aie::store_v(tmp,aie::upshift(mx.unpack(),16));
  } else {
    aie::vector<int32,64> mx=aie::zeros<int32,64>();
    AIE_LOOP_MIN_ITERATION_COUNT(48)
    for(int kb=0;kb<48;++kb) mx=aie::max(mx,aie::bit_and((int32)0x7fffffff,aie::load_v<64>((const int32*)a+kb*64)));
    aie::store_v(tmp,mx);
  }
  for(int t=0;t<8;++t) {
    int32 bits=aie::reduce_max(aie::load_v<8>(tmp+t*8));
    bits=bits>0x3727c5ac?bits:0x3727c5ac;                     // 1e-5f
    const int32 e=(bits>>23)-141+((bits&0x7fffff)>0x7e0000);
    const int32 m=(e+150)*(1<<23)+0x400000;                    // 1.5 * 2^(23+e)
    aie::store_v(pat+t*8,aie::broadcast<int32,8>(m));
    aie::store_v(pat+64+t*8,aie::broadcast<int32,8>(m+(8<<23)));
  }
  const aie::vector<int32,64> mv=aie::load_v<64>(pat);
  acc64f mf;
  mf.from_vector(mv.cast_to<float>());
  const acc64i mi(mv);
  if(isbf) quant_codes((const bfloat16*)a,q,mf,mi);
  else quant_codes((const float*)a,q,mf,mi);
}

#include "gelu_lut.h"
// erf GELU by table: the input rounds to bf16, then one of 128 linear pieces over [-8, 8) from
// gelu_lut.py (4 KB of tables), against the exact GELU of that bf16 input worst error as gelu_lut.py
// prints. The output is bf16, as the next quantization reads it. This is aie::linear_approx<bfloat16,
// aie::lut<4, float, bfloat16>> (step bits -3, index bias 64) without its scratch-pad delay line, which
// Peano spills around every call: the same lookup, slope and offset shuffles and MAC.
static inline v16bfloat16 gelu16(v16bfloat16 x) {
  const int8 *ab=(const int8*)gelu_lut_ab+(kGeluPieces/2)*16,*cd=(const int8*)gelu_lut_cd+(kGeluPieces/2)*16;
  v16int32 idx=::bfloat16_to_int(x,kGeluShift);
  idx=::min(::max(idx,::broadcast_to_v16int32(-(int)(kGeluPieces/2)*16)),::broadcast_to_v16int32((int)(kGeluPieces/2)*16-1));
  v32bfloat16 c0,c1;
  ::load_lut_2x_float(ab,cd,idx,c0,c1);
  v32accfloat acc=::set_v32accfloat(1,(v16accfloat)::shuffle(c0,c1,T32_16x2_hi));
  acc=::mac_elem_32(::shuffle(c0,c1,T16_16x4_lo),::set_v32bfloat16(1,x),acc);
  return ::to_v16bfloat16(::extract_v16accfloat(acc,1));
}
static inline bf64 gelu64(acc64f y) {
  const bf64 x=y.to_vector<bfloat16>();
  return aie::concat(aie::vector<bfloat16,16>(gelu16(x.extract<16>(0))),aie::vector<bfloat16,16>(gelu16(x.extract<16>(1))),
                     aie::vector<bfloat16,16>(gelu16(x.extract<16>(2))),aie::vector<bfloat16,16>(gelu16(x.extract<16>(3))));
}

// Weight packet (bert_ref.weight_packet): 8 output channels of a 384-input projection. The byte at
// (K block kb, input k, output n) is the int8 weight of input channel 8 kb + k: 64 bytes a K block, a
// B operand of mac_8x8_8x8. At byte 3072 comes the bias (fp32) and at 3328 the row scale (bf16), each
// [t][8] like the accumulators.
//
// One accumulator takes the hi digits and one the lo digits. Adding quant's patterns makes each int32
// sum, read as fp32, 1.5 * 2^(23 + e') + acc * 2^e' exactly (e' = e + 8 for hi, e for lo; the packer
// keeps |acc| < 2^22); subtracting the constants and adding the two leaves u, the sum times the
// activation scale. y = bias + u * scale, with u split into bf16 hi/lo halves.
//
// kind: Q=0, K=1, V=2, residual=3, GELU=4; j is the packet's place among the projection's 48. Q and GELU
// outputs are bf16 chunks of q. Residual outputs add to x. K and V go out in their head's slot of the
// output packet as bfp16, mantissas [chunk][64 bytes] (K at 0, V at 256), exponents [chunk][8 bytes] (K
// at 512, V at 544): K in blocks along the head dimension, V transposed (blocks along the tokens).
inline __attribute__((noinline)) void project(const int8 *__restrict w,const int8 *__restrict aq,const int32 *__restrict pat,
    float *__restrict x,bfloat16 *__restrict q,uint8 *__restrict kv,int j,int kind) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  v64acc32 h=aie::zeros<acc32,64>(),l=aie::zeros<acc32,64>();
  AIE_LOOP_MIN_ITERATION_COUNT(48)
  for(int kb=0;kb<48;++kb) {
    const v64int8 b=aie::load_v<64>(w+kb*64);
    h=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq+kb*128),b,h);
    l=::mac_8x8_8x8((v64int8)aie::load_v<64>(aq+kb*128+64),b,l);
  }
  const aie::vector<int32,64> pl=aie::load_v<64>(pat),ph=aie::load_v<64>(pat+64);
  acc64f cl,ch;
  cl.from_vector(pl.cast_to<float>());
  ch.from_vector(ph.cast_to<float>());
  const acc64f fl=aie::sub(acc64i(::add(l,(v64acc32)acc64i(pl))).cast_to<accfloat>(),cl);
  const acc64f fh=aie::sub(acc64i(::add(h,(v64acc32)acc64i(ph))).cast_to<accfloat>(),ch);
  const acc64f u=aie::add(fh,fl);
  const bf64 uh=u.to_vector<bfloat16>();
  const bf64 ul=aie::sub(u,uh).to_vector<bfloat16>();
  const bf64 ws=aie::load_v<64>((const bfloat16*)(w+3328));
  acc64f y;
  y.from_vector(aie::load_v<64>((const float*)(w+3072)));
  y=aie::mac(y,uh,ws);
  y=aie::mac(y,ul,ws);
  uint8 *head=kv+(j>>2)*kHeadBytes;
  const int c=j&3;
  switch(kind) {
  case 0:
    aie::store_v(q+j*64,y.to_vector<bfloat16>());
    break;
  case 1:
    store_bfp((int8*)head+c*64,(uint32*)(head+512)+c*2,bfp64(y));
    break;
  case 2: {
    // V transposed: [8 dims][8 tokens].
    const aie::vector<float,64> f=y.to_vector<float>();
    auto [t0,t1]=aie::interleave_zip(aie::transpose(f.extract<32>(0),4,8),aie::transpose(f.extract<32>(1),4,8),4);
    acc64f k;
    k.from_vector(aie::concat(t0,t1));
    store_bfp((int8*)head+256+c*64,(uint32*)(head+544)+c*2,bfp64(k));
    break;
  }
  case 3: {
    acc64f r;
    r.from_vector(aie::load_v<64>(x+j*64));
    aie::store_v(x+j*64,aie::add(r,y).to_vector<float>());
    break;
  }
  default:
    aie::store_v(q+j*64,gelu64(y));
  }
}

inline __attribute__((noinline)) v16f rsqrt(v16f x) {
  auto r=aie::sub(aie::broadcast<int32,16>(0x5f3759df),aie::downshift(x.cast_to<int32>(),1)).cast_to<float>();
  auto half=fscaleN<16>(x,.5f);
  for(int i=0;i<4;++i) r=fmulN<16>(r,fsubN<16>(aie::broadcast<float,16>(1.5f),fmulN<16>(half,fmulN<16>(r,r))));
  return r;
}

// LayerNorm (eps 1e-12) of each token's 384 channels: 48 chunks [8 tokens][8].
inline __attribute__((noinline)) void norm_sum(const float *x,float *tmp) {
  acc64f s=aie::zeros<accfloat,64>();
  for(int k=0;k<48;++k) s=aie::add(s,aie::load_v<64>(x+k*64));
  aie::store_v(tmp,s.to_vector<float>());
}
// The 8 rows' sums of [8][8] partial sums (pairs of lanes added three times), / 384, + eps, into
// dest[0..7] (dest[8..15] get the same).
inline __attribute__((noinline)) void norm_rows(const float *tmp,float *dest,float eps) {
  const aie::vector<float,64> v=aie::load_v<64>(tmp);
  const aie::vector<float,32> a=faddN<32>(aie::filter_even(v,1),aie::filter_odd(v,1));
  const aie::vector<float,16> b=faddN<16>(aie::filter_even(a,1),aie::filter_odd(a,1));
  const aie::vector<float,8> c=faddN<16>(aie::concat(aie::filter_even(b,1),aie::filter_even(b,1)),
                                         aie::concat(aie::filter_odd(b,1),aie::filter_odd(b,1))).extract<8>(0);
  aie::store_v(dest,faddN<16>(fscaleN<16>(aie::concat(c,c),1.f/384.f),aie::broadcast<float,16>(eps)));
}
// Products of fp32 values by bf16 hi/lo halves: d = dh + dl, so d * d = dh dh + 2 dh dl (+ dl dl, below
// fp32's rounding). The LayerNorm packet carries gamma already split (bert_ref.parameter_packet).
inline __attribute__((noinline)) void norm_sq(const float *__restrict x,const float *__restrict mean,float *__restrict tmp) {
  const auto m=rows8(mean);
  acc64f s0=aie::zeros<accfloat,64>(),s1=aie::zeros<accfloat,64>();
  for(int k=0;k<48;k+=2) {
    acc64f d0,d1;
    d0.from_vector(fsubN<64>(aie::load_v<64>(x+k*64),m));
    d1.from_vector(fsubN<64>(aie::load_v<64>(x+k*64+64),m));
    const bf64 dh0=d0.to_vector<bfloat16>(),dl0=aie::sub(d0,dh0).to_vector<bfloat16>();
    const bf64 dh1=d1.to_vector<bfloat16>(),dl1=aie::sub(d1,dh1).to_vector<bfloat16>();
    s0=aie::mac(s0,dh0,dh0);s0=aie::mac(s0,dh0,dl0);s0=aie::mac(s0,dl0,dh0);
    s1=aie::mac(s1,dh1,dh1);s1=aie::mac(s1,dh1,dl1);s1=aie::mac(s1,dl1,dh1);
  }
  aie::store_v(tmp,aie::add(s0,s1).to_vector<float>());
}
static inline bf64 rep8b(const bfloat16 *p) {
  const auto v=aie::load_v<8>(p);
  return aie::concat(aie::concat(v,v,v,v),aie::concat(v,v,v,v));
}
// y = (x - mean) r gamma + beta, r = 1 / sqrt(var + eps): t = (x - mean) r, then t gamma, each product
// from hi/lo halves (gamma's from the packet, r's split once).
inline __attribute__((noinline)) void norm_out(float *__restrict x,const float *__restrict p,const float *__restrict mean,const float *__restrict var) {
  const auto m=rows8(mean);
  acc64f ra;
  ra.from_vector(rows8(var));
  const bf64 rh=ra.to_vector<bfloat16>(),rl=aie::sub(ra,rh).to_vector<bfloat16>();
  const bfloat16 *__restrict g=(const bfloat16*)p;
  for(int k=0;k<48;k+=2) {      // two chunks a pass, loaded before either is stored, so they overlap
    acc64f d0,d1;
    d0.from_vector(fsubN<64>(aie::load_v<64>(x+k*64),m));
    d1.from_vector(fsubN<64>(aie::load_v<64>(x+k*64+64),m));
    const bf64 dh0=d0.to_vector<bfloat16>(),dl0=aie::sub(d0,dh0).to_vector<bfloat16>();
    const bf64 dh1=d1.to_vector<bfloat16>(),dl1=aie::sub(d1,dh1).to_vector<bfloat16>();
    acc64f t0=aie::mul(dh0,rh),t1=aie::mul(dh1,rh);
    t0=aie::mac(t0,dh0,rl);t0=aie::mac(t0,dl0,rh);
    t1=aie::mac(t1,dh1,rl);t1=aie::mac(t1,dl1,rh);
    const bf64 th0=t0.to_vector<bfloat16>(),tl0=aie::sub(t0,th0).to_vector<bfloat16>();
    const bf64 th1=t1.to_vector<bfloat16>(),tl1=aie::sub(t1,th1).to_vector<bfloat16>();
    acc64f y0,y1;
    y0.from_vector(rep8(p+512+k*8));y1.from_vector(rep8(p+520+k*8));
    const bf64 gh0=rep8b(g+k*8),gl0=rep8b(g+384+k*8),gh1=rep8b(g+8+k*8),gl1=rep8b(g+392+k*8);
    y0=aie::mac(y0,th0,gh0);y0=aie::mac(y0,th0,gl0);y0=aie::mac(y0,tl0,gh0);
    y1=aie::mac(y1,th1,gh1);y1=aie::mac(y1,th1,gl1);y1=aie::mac(y1,tl1,gh1);
    aie::store_v(x+k*64,y0.to_vector<float>());
    aie::store_v(x+k*64+64,y1.to_vector<float>());
  }
}
inline __attribute__((noinline)) void norm(float *x,const float *p) {
  aie::set_rounding(aie::rounding_mode::conv_even);   // the input LayerNorm is a dispatch's first arithmetic
  alignas(64) float tmp[64],mean[16],var[16];
  norm_sum(x,tmp);norm_rows(tmp,mean,0.f);norm_sq(x,mean,tmp);norm_rows(tmp,var,1e-12f);
  aie::store_v(var,rsqrt(aie::load_v<16>(var)));
  norm_out(x,p,mean,var);
}

// bias[i] (bf16), i = (key/8)*64 + row*8 + key%8 over the slot's 256 keys: 0 where the core's row may
// attend to the key (same nonzero segment), else -1000: finite, so that a core whose rows are all
// padding still takes ordinary exponentials, and far enough down that a masked key's exponential is
// 2^-126 (the saturated floor of exp2_64, nothing after the bfp16 rounding) against any key it is
// masked from. seg: the dispatch's 256 segment IDs.
inline __attribute__((noinline)) void attention_bias(const int32 *seg,bfloat16 *bias,int core) {
  const int32 *rs=seg+8*core;
  // Lanes [row][key] for rows 0-3 (r0) and 4-7 (r1): each row's segment ID repeated over the 8 keys.
  aie::vector<int32,32> r0,r1;
  for(int r=0;r<4;++r) {
    r0.insert(r,aie::broadcast<int32,8>(rs[r]));
    r1.insert(r,aie::broadcast<int32,8>(rs[4+r]));
  }
  const aie::vector<bfloat16,32> zero=aie::zeros<bfloat16,32>(),off=aie::broadcast<bfloat16,32>((bfloat16)-1000.f);
#pragma clang loop unroll(disable)
  for(int kb=0;kb<32;++kb) {
    const aie::vector<int32,8> k8=aie::load_v<8>(seg+kb*8);
    const aie::vector<int32,32> kv=aie::concat(k8,k8,k8,k8);
    const auto real=aie::neq(kv,(int32)0);
    aie::store_v(bias+kb*64,aie::select(off,zero,aie::eq(kv,r0) & real));
    aie::store_v(bias+kb*64+32,aie::select(off,zero,aie::eq(kv,r1) & real));
  }
}

// Attention scores in the log2 domain, so softmax needs 2^x: the 1/sqrt(32) score scale and log2(e)
// are one constant, folded into the queries.
static constexpr float kScoreLog2 = .1767766952966369f * 1.4426950408889634f;
// 2^(x - m) on 64 lanes for integers m, with no accumulator constants (they would not
// stay in registers): constants enter as bf16 MAC operands. r = round(x) by the 1.5 * 2^23 magic
// constant, whose sum's low 16 bits are also r; f = x - r in [-0.5, 0.5]; 2^f by a cubic with
// p(0) = 1 (1e-4 relative) with f in bf16 (|error| < 7e-4 relative, against the bfp16 the
// probabilities are rounded to, 8-bit mantissas); and r - m added to the exponent bits, saturated at
// -126 (masked scores, attention_bias, end up there).
static inline acc64f exp2_64(const acc64f &x,const aie::vector<int16,64> &m) {
  const bf64 one=aie::broadcast<bfloat16,64>(1.f);
  const acc64f t=aie::mac(x,one,aie::broadcast<bfloat16,64>(12582912.f));
  const acc64f r=aie::mac(t,one,aie::broadcast<bfloat16,64>(-12582912.f));
  const acc64f f=aie::sub(x,r);
  const aie::vector<int16,64> n=aie::filter_even(t.to_vector<float>().cast_to<int16>(),1);
  acc64i n23;
  n23.from_vector(aie::max(aie::sub(n,m),(int16)-126),23);
  const bf64 fh=f.to_vector<bfloat16>();
  const bfloat16 c1h=(bfloat16)0.69328289f,c1l=(bfloat16)(0.69328289f-(float)c1h);
  acc64f lo=aie::mul(fh,aie::broadcast<bfloat16,64>(c1h));
  lo=aie::mac(lo,fh,aie::broadcast<bfloat16,64>(c1l));
  lo=aie::mac(lo,one,one);
  acc64f hi=aie::mul(fh,aie::broadcast<bfloat16,64>((bfloat16)0.05500855f));
  hi=aie::mac(hi,one,aie::broadcast<bfloat16,64>((bfloat16)0.24221029f));
  const acc64f pf=aie::mac(lo,aie::mul(fh,fh).to_vector<bfloat16>(),hi.to_vector<bfloat16>());
  return acc64i(::add((v64acc32)pf.cast_to<acc32>(),(v64acc32)n23)).cast_to<accfloat>();
}

// out = o / row sums, into this head's chunks of q. The sums [8][8] repeat each row's sum across its
// 8 lanes, the same layout as o's chunks, so 1 / sums is the multiplier as it stands: a bit-trick seed
// (12%) and three Newton steps r = r (2 - s r); then o * r from bf16 hi/lo halves.
inline __attribute__((noinline)) void finish_attention(const float *work,bfloat16 *q,int head) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const aie::vector<float,64> sv=aie::max(aie::load_v<64>(work+256),aie::broadcast<float,64>(1e-20f));
  aie::vector<float,64> y=aie::sub(aie::broadcast<int32,64>(0x7ef311c3),sv.cast_to<int32>()).cast_to<float>();
#pragma clang loop unroll(disable)
  for(int i=0;i<3;++i) y=fmulN<64>(y,fsubN<64>(aie::broadcast<float,64>(2.f),fmulN<64>(sv,y)));
  acc64f inv;
  inv.from_vector(y);
  const bf64 ih=inv.to_vector<bfloat16>(),il=aie::sub(inv,ih).to_vector<bfloat16>();
#pragma clang loop unroll(disable)
  for(int c=0;c<4;++c) {
    acc64f o;
    o.from_vector(aie::load_v<64>(work+c*64));
    const bf64 oh=o.to_vector<bfloat16>(),ol=aie::sub(o,oh).to_vector<bfloat16>();
    acc64f y2=aie::mul(oh,ih);
    y2=aie::mac(y2,oh,il);
    y2=aie::mac(y2,ol,ih);
    aie::store_v(q+(head*4+c)*64,y2.to_vector<bfloat16>());
  }
}

// One head's online softmax over one element: 32 keys, 4 producer cores' K and V (1024 bytes a core:
// project's head slot, K and V^T as bfp16). The matrix products are aie2p's native block floating
// point (bfp16: 8 values share an exponent) on mac_8x8_8x8T, C[8][8] += A[8][8] x B[8][8]^T: scores
// take the 8 queries' 8-dim chunks (pre-scaled by kScoreLog2) against a producer's 8 keys' chunks
// (blocks along the head dimension, as project sent them); the output takes the 8 keys'
// probabilities (C's own layout) against that producer's V chunk transposed (blocks along keys), and
// the row sums come from the same probabilities against ones. After the head's last element its
// output replaces its queries in q. work (floats): o [chunk][8][8] at 0, row sums [8][8] at 256,
// scores [producer][8][8] at 320, the queries as bfp16 at 576 (4 chunks: 64 mantissa bytes each, then
// the exponents), the probabilities likewise at 656.
static constexpr int kLastElement=7;
inline __attribute__((noinline)) void attend(bfloat16 *q,const uint8 *e,float *work,
    float *ml,const bfloat16 *bias,int head,int el) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float *s=work+320;
  int8 *qm=(int8*)(work+576),*pm=(int8*)(work+656);   // 64-byte aligned mantissas
  uint32 *qe=(uint32*)(qm+256),*pe=(uint32*)(pm+256);
  if(el==0) {
    for(int i=0;i<320;i+=32) aie::store_v(work+i,aie::zeros<float,32>());
    const bfloat16 kh=(bfloat16)kScoreLog2,kl=(bfloat16)(kScoreLog2-(float)kh);
#pragma clang loop unroll(disable)
    for(int c=0;c<4;++c) {
      const bf64 qc=aie::load_v<64>(q+(head*4+c)*64);
      acc64f t=aie::mul(qc,aie::broadcast<bfloat16,64>(kh));
      store_bfp(qm+c*64,qe+c*2,bfp64(aie::mac(t,qc,aie::broadcast<bfloat16,64>(kl))));
    }
  }
  bf64 top;   // bf16: its maximum orders negative values; an fp32 vector maximum does not
  {
    // Four accumulator chains (the producers) over the 4 head-dimension chunks.
    const bfloat16 *bb=bias+el*256;
    acc64f s0,s1,s2,s3;
    s0.from_vector(aie::load_v<64>(bb));s1.from_vector(aie::load_v<64>(bb+64));
    s2.from_vector(aie::load_v<64>(bb+128));s3.from_vector(aie::load_v<64>(bb+192));
#pragma clang loop unroll(disable)
    for(int c=0;c<4;++c) {
      const v64bfp16ebs8 qc=load_bfp(qm+c*64,qe+c*2);
      const int8 *km=(const int8*)e+c*64;
      const uint32 *ke=(const uint32*)(e+512)+c*2;
      s0=acc64f(::mac_8x8_8x8T(qc,load_bfp(km,ke),(v64accfloat)s0));
      s1=acc64f(::mac_8x8_8x8T(qc,load_bfp(km+1024,ke+256),(v64accfloat)s1));
      s2=acc64f(::mac_8x8_8x8T(qc,load_bfp(km+2048,ke+512),(v64accfloat)s2));
      s3=acc64f(::mac_8x8_8x8T(qc,load_bfp(km+3072,ke+768),(v64accfloat)s3));
    }
    aie::store_v(s,s0.to_vector<float>());aie::store_v(s+64,s1.to_vector<float>());
    aie::store_v(s+128,s2.to_vector<float>());aie::store_v(s+192,s3.to_vector<float>());
    top=aie::max(aie::max(s0.to_vector<bfloat16>(),s1.to_vector<bfloat16>()),
                 aie::max(s2.to_vector<bfloat16>(),s3.to_vector<bfloat16>()));
  }
  // Each row keeps its own running maximum (int32 [row] in ml: its largest score, rounded to bf16 and
  // then to an integer; [row][key] lanes fold pairwise), so a row far below its neighbours keeps its
  // own exponent range. When a row's
  // maximum rises, its earlier sums scale by 2^(old - new), floored at 2^-126.
  const aie::vector<bfloat16,32> t4=aie::max(aie::filter_even(top,1),aie::filter_odd(top,1));
  const aie::vector<bfloat16,16> t2=aie::max(aie::filter_even(t4,1),aie::filter_odd(t4,1));
  const aie::vector<bfloat16,16> t1=aie::max(aie::concat(aie::filter_even(t2,1),aie::filter_even(t2,1)),
                                             aie::concat(aie::filter_odd(t2,1),aie::filter_odd(t2,1)));
  aie::vector<int32,16> next(::bfloat16_to_int((v16bfloat16)t1,0));
  int32 *rowmax=(int32*)ml;
  if(el) {
    const aie::vector<int32,16> prev=aie::load_v<16>(rowmax);
    next=aie::max(next,prev);
    if(aie::reduce_max(aie::sub(next,prev))>0) {
      alignas(64) int32 rf[16];
      aie::store_v(rf,aie::upshift(aie::max(aie::add(aie::sub(prev,next),(int32)127),(int32)1),23));
      acc64f fa;
      fa.from_vector(rows8((const float*)rf));
      const bf64 fb=fa.to_vector<bfloat16>();
#pragma clang loop unroll(disable)
      for(int i=0;i<320;i+=64) {
        // Three bf16 parts hold all 24 bits, so the scaling is exact (a row with factor 1 keeps its sums).
        acc64f w;
        w.from_vector(aie::load_v<64>(work+i));
        const bf64 wh=w.to_vector<bfloat16>();
        const acc64f rest=aie::sub(w,wh);
        const bf64 wm=rest.to_vector<bfloat16>(),wl=aie::sub(rest,wm).to_vector<bfloat16>();
        aie::store_v(work+i,aie::mac(aie::mac(aie::mul(wh,fb),wm,fb),wl,fb).to_vector<float>());
      }
    }
  }
  aie::store_v(rowmax,next);
  const aie::vector<int16,64> rowm=aie::concat(
      aie::concat(aie::broadcast<int16,8>((int16)rowmax[0]),aie::broadcast<int16,8>((int16)rowmax[1]),
                  aie::broadcast<int16,8>((int16)rowmax[2]),aie::broadcast<int16,8>((int16)rowmax[3])),
      aie::concat(aie::broadcast<int16,8>((int16)rowmax[4]),aie::broadcast<int16,8>((int16)rowmax[5]),
                  aie::broadcast<int16,8>((int16)rowmax[6]),aie::broadcast<int16,8>((int16)rowmax[7])));
#pragma clang loop unroll(disable)
  for(int kb=0;kb<4;++kb) {
    acc64f x;
    x.from_vector(aie::load_v<64>(s+kb*64));
    store_bfp(pm+kb*64,pe+kb*2,bfp64(exp2_64(x,rowm)));
  }
  {
    acc64f os;
    os.from_vector(aie::load_v<64>(work+256));
    const acc64f one=ups64(aie::broadcast<bfloat16,64>(1.f));
#pragma clang loop unroll(disable)
    for(int kb=0;kb<4;++kb) os=acc64f(::mac_8x8_8x8T(load_bfp(pm+kb*64,pe+kb*2),bfp64(one),(v64accfloat)os));
    aie::store_v(work+256,os.to_vector<float>());
  }
  {
    // The four output chunks: four accumulator chains over the 4 producers.
    acc64f o0,o1,o2,o3;
    o0.from_vector(aie::load_v<64>(work));o1.from_vector(aie::load_v<64>(work+64));
    o2.from_vector(aie::load_v<64>(work+128));o3.from_vector(aie::load_v<64>(work+192));
#pragma clang loop unroll(disable)
    for(int kb=0;kb<4;++kb) {
      // V^T: producer kb's chunks, [8 dims][8 tokens] (blocks along the keys).
      const int8 *vm=(const int8*)(e+kb*1024+256);
      const uint32 *ve=(const uint32*)(e+kb*1024+544);
      const v64bfp16ebs8 p=load_bfp(pm+kb*64,pe+kb*2);
      o0=acc64f(::mac_8x8_8x8T(p,load_bfp(vm,ve),(v64accfloat)o0));
      o1=acc64f(::mac_8x8_8x8T(p,load_bfp(vm+64,ve+2),(v64accfloat)o1));
      o2=acc64f(::mac_8x8_8x8T(p,load_bfp(vm+128,ve+4),(v64accfloat)o2));
      o3=acc64f(::mac_8x8_8x8T(p,load_bfp(vm+192,ve+6),(v64accfloat)o3));
    }
    aie::store_v(work,o0.to_vector<float>());aie::store_v(work+64,o1.to_vector<float>());
    aie::store_v(work+128,o2.to_vector<float>());aie::store_v(work+192,o3.to_vector<float>());
  }
  if(el==kLastElement) finish_attention(work,q,head);
}
