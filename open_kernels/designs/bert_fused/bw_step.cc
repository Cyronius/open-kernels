#include "bert_wide.h"
// A layer, one element pair a call (README.md, Wide): a pair is one 8-channel packet, two K/V elements or a LayerNorm.
enum : uint8 { kProject=0,kAttend=1,kNorm=2, kQuantX=1,kQuantQ=2,kFromQ=4 };
struct Seg { uint16 start; uint8 op,kind,flags; };
static constexpr int kP=kChunks+kParams,kAtt=4*BW_HEADS,kSteps=12*kP+kAtt+2;
// The layer's segments in step order; a segment's flags act at its first step.
static constexpr Seg kSegs[]={
  {0,kProject,1,kQuantX},{kP,kProject,2,0},{2*kP,kProject,0,0},{3*kP,kAttend,0,0},
  {3*kP+kAtt,kProject,3,kFromQ|kQuantQ},{4*kP+kAtt,kNorm,0,0},
  {4*kP+kAtt+1,kProject,4,kQuantX},{5*kP+kAtt+1,kProject,3,kFromQ|kQuantQ},
  {6*kP+kAtt+1,kProject,4,0},{7*kP+kAtt+1,kProject,3,kFromQ|kQuantQ},
  {8*kP+kAtt+1,kProject,4,0},{9*kP+kAtt+1,kProject,3,kFromQ|kQuantQ},
  {10*kP+kAtt+1,kProject,4,0},{11*kP+kAtt+1,kProject,3,kFromQ|kQuantQ},
  {12*kP+kAtt+1,kNorm,0,0},{kSteps,kNorm,0,0}};

extern "C" void bw_step(const uint8 *a,const uint8 *b,float *x,bfloat16 *q,float *w,float *ml,
                        const bfloat16 *bias,int8 *aq,int32 *pat,uint8 *kv,int32 *st,uint8 *pc) {
#ifdef BF_STUB
  return;
#endif
  const int i=st[0];
  st[0]=i==kSteps-1 ? 0 : i+1;
  int s=i ? st[4] : 0;
  if(i==kSegs[s+1].start) ++s;
  st[4]=s;
  const Seg g=kSegs[s];
  const int r=i-g.start;
  if(r==0 && (g.flags&kQuantX)) quant(x,aq,pat,0);
  if(r==0 && (g.flags&kQuantQ)) quant(q,(int8*)q,pat+128,1);
  if(g.op==kProject) {
    const int8 *src=g.flags&kFromQ ? (const int8*)q : aq;
    if(kParams && r==0) params(a,b,pc);
    else project((const int8*)a,(const int8*)b,src,g.flags&kFromQ ? pat+128 : pat,x,q,kv,pc,r-kParams,g.kind);
  } else if(g.op==kAttend) {
    const int el=2*(r&3);
    attend(q,a,w,ml,bias+el*128,r>>2,el,0);
    attend(q,b,w,ml,bias+el*128+128,r>>2,el+1,el==6);
  } else {
    norm(x,(const bfloat16 *)a,(const float *)b);
  }
}
