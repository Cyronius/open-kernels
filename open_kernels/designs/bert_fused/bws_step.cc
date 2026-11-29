#include "bert_wide.h"
// A slot phase, one element pair a call (README.md, Wide): phase 0 is K and V, phase 1 the rest of the layer.
enum : uint8 { kProject=0,kAttend=1,kNorm=2,kFirstNorm=3, kQuantX=1,kQuantQ=2,kFromQ=4 };
struct Seg { uint16 start; uint8 op,kind,flags; };
static constexpr int kP=kChunks+kParams,kAtt=BW_HEADS*4*BW_SLOTS,kHeadShift=BW_SLOTS==4 ? 4 : 3;
// Both phases start with the input LayerNorm's pair, which acts in the first layer only.
static constexpr Seg kSegs0[]={{0,kFirstNorm,0,0},{1,kProject,1,kQuantX},{1+kP,kProject,2,0},{1+2*kP,kNorm,0,0}};
static constexpr Seg kSegs1[]={
  {0,kFirstNorm,0,0},{1,kProject,0,kQuantX},{1+kP,kAttend,0,0},
  {1+kP+kAtt,kProject,3,kFromQ|kQuantQ},{1+2*kP+kAtt,kNorm,0,0},
  {2+2*kP+kAtt,kProject,4,kQuantX},{2+3*kP+kAtt,kProject,3,kFromQ|kQuantQ},
  {2+4*kP+kAtt,kProject,4,0},{2+5*kP+kAtt,kProject,3,kFromQ|kQuantQ},
  {2+6*kP+kAtt,kProject,4,0},{2+7*kP+kAtt,kProject,3,kFromQ|kQuantQ},
  {2+8*kP+kAtt,kProject,4,0},{2+9*kP+kAtt,kProject,3,kFromQ|kQuantQ},
  {2+10*kP+kAtt,kNorm,0,0},{3+10*kP+kAtt,kNorm,0,0}};

// tag = 2 * core + phase; st[0] counts the phase's steps (bws_load resets it), st[2] is the slot, st[3] the first-layer flag.
extern "C" void bws_step(const uint8 *a,const uint8 *b,float *x,bfloat16 *q,float *w,float *ml,
                         const int32 *seg,bfloat16 *bt,int8 *aq,int32 *pat,uint8 *kv,int32 *st,uint8 *pc,int tag) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[0];
  st[0]=i+1;
  const Seg *segs=tag&1 ? kSegs1 : kSegs0;
  int s=i ? st[4] : 0;
  if(i==segs[s+1].start) ++s;
  st[4]=s;
  const Seg g=segs[s];
  const int r=i-g.start;
  if(r==0 && (g.flags&kQuantX)) quant(x,aq,pat,0);
  if(r==0 && (g.flags&kQuantQ)) quant(q,(int8*)q,pat+128,1);
  if(g.op==kProject) {
    const int8 *src=g.flags&kFromQ ? (const int8*)q : aq;
    if(kParams && r==0) params(a,b,pc);
    else project((const int8*)a,(const int8*)b,src,g.flags&kFromQ ? pat+128 : pat,x,q,kv,pc,r-kParams,g.kind);
  } else if(g.op==kAttend) {
    const int el=2*(r&(4*BW_SLOTS-1));
    const int32 *rs=seg+st[2]*128+8*(tag>>1);
    bias_element(seg+el*16,rs,bt);
    attend(q,a,w,ml,bt,r>>kHeadShift,el,0);
    bias_element(seg+el*16+16,rs,bt);
    attend(q,b,w,ml,bt,r>>kHeadShift,el+1,el==8*BW_SLOTS-2);
  } else if(g.op==kNorm || st[3]) {
    norm(x,(const bfloat16 *)a,(const float *)b);
  }
}
