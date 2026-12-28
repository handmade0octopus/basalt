// 1214 only: Q-B -> 32 heads -> four O-A groups -> one half of O-B on each rank.
#pragma once
#include "models/deepseek41/tp_pair.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_attn.hpp"

namespace basalt::models::deepseek41 {

void tp_four_groups(const void*, const void*, float*, int, void*);
void tp_decode_keys(const MqaBatchArgs&, uint8_t*, uint8_t*, int*, int*, void*);
void tp_group_order(int*, int, void*);

class TpHeads {
    static constexpr int H=32, Q=H*kAttnHeadDim, G=4, O=G*kAttnOutRank, Cap=1024;
    static constexpr int MaxPos=1048576;
    TpPair& pair;
    struct Side {
        void *qb[40]{}, *oa[40]{}, *aq=nullptr;
        float *q=nullptr, *a=nullptr, *o=nullptr, *ws=nullptr;
        int* order=nullptr;
    } side[2];
    uint8_t *win=nullptr, *comp=nullptr;
    int *pos=nullptr, *sel=nullptr;
    int64_t visible=0;
    int last=-1;
    const void* source=nullptr;
    uint64_t reads=0, writes=0, copied=0;

    void query(int r, int il, int n, const void* q8, const int* at, const RopeTable& rope, bool prompt, cudaStream_t s) {
        auto& x=side[r];
        pair.rank_[r].product(x.qb[il],Q,kAttnQRank,q8,n,x.q,prompt,s,true);
        rope_rows(x.q,n*H,kAttnHeadDim,H,at,rope,false,s);
    }
    void output(int r, int il, int n, bool prompt, float* out, cudaStream_t s) {
        namespace mmq=basalt::prefill::mmq;
        auto& x=side[r];
        auto& rank=pair.rank_[r];
        if (prompt) {
            tp_group_order(x.order,n,s);
            mmq::quantize(x.a,x.order,x.aq,8,kAttnGroupIn,kAttnGroupIn,G*n,s);
            mmq::Product p;
            p.w=x.oa[il]; p.type=8; p.w_rows=kAttnOutRank; p.w_cols=kAttnGroupIn;
            p.n=G; p.expert_bytes=TpPair::bytes(kAttnGroupIn)*kAttnOutRank;
            p.xq=x.aq; p.bounds=x.order+G*n; p.ids=x.order;
            p.total_rows=G*n; p.max_rows=n; p.dst=x.o; p.ld_dst=kAttnOutRank;
            rank.mmq->run(p,s);
            mmq::quantize(x.o,nullptr,rank.q,8,O,O,n,s);
        } else {
            tp_four_groups(x.oa[il],x.aq,x.o,n,s);
            kernels::native_quantize_q8_1(x.o,rank.q,O,n,s);
        }
        rank.product(rank.layers[il].w[TpPair::Output],kAttnEmbd,O,rank.q,n,out,prompt,s);
    }
    template<class Compute>
    bool both(int n, bool prompt, float* out, cudaStream_t st, Compute compute, std::string& err) {
        const kernels::PdlScope scope(false);
        auto& a=pair.rank_[0];
        auto& b=pair.rank_[1];
        const auto s=pair.remote_;
        const size_t count=(size_t)n*kAttnEmbd;
        if (cudaEventRecord(a.event,st)!=cudaSuccess) return TpPair::failure(err,"head fork");
        {
            core::OnDevice here(b.dev);
            if (cudaStreamWaitEvent(s,a.event)!=cudaSuccess || !compute(1,b.partial,s))
                return TpPair::failure(err,"peer heads");
            if (prompt && cudaMemcpyPeerAsync(a.partial,a.dev,b.partial,b.dev,count*4,s)!=cudaSuccess)
                return TpPair::failure(err,"head partial");
            if (cudaEventRecord(b.event,s)!=cudaSuccess) return TpPair::failure(err,"head signal");
        }
        if (!compute(0,out,st) || cudaStreamWaitEvent(st,b.event)!=cudaSuccess) return TpPair::failure(err,"head join");
        kernels::add_inplace(out,prompt?a.partial:b.partial,count,st);
        return true;
    }
public:
    explicit TpHeads(TpPair& p):pair(p) {}
    ~TpHeads() {
        basalt::log::info("basalt deepseek41","TP heads 32+32 prompt rows %llu decode submissions %llu KV bytes %llu",
                          (unsigned long long)reads,(unsigned long long)writes,(unsigned long long)copied);
    }
    bool plan(const Pack& pack, int file, core::LoadPlan& plan, std::string& err) {
        namespace mmq=basalt::prefill::mmq;
        for (int r:{0,1}) {
            auto& rank=pair.rank_[r];
            auto& x=side[r];
            core::OnDevice here(rank.dev);
            if (!rank.alloc(x.q,Cap*Q*4) || !rank.alloc(x.a,Cap*Q*4) ||
                !rank.alloc(x.o,Cap*O*4) || !rank.alloc(x.aq,mmq::q8_bytes(Cap*G,kAttnGroupIn)) ||
                !rank.alloc(x.order,(Cap*G+5)*4) || !rank.alloc(x.ws,(sparse_mqa_workspace_floats(kMaxT,kTopK)+64)*4))
                return TpPair::failure(err,"head workspace");
            if (r && (!rank.alloc(win,kAttnMaxRows*kWindow*kWinRowBytes) ||
                      !rank.alloc(comp,(size_t)MaxPos*kCompRowBytes) || !rank.alloc(pos,3*Cap*4+Cap*4) ||
                      !rank.alloc(sel,Cap*kTopK*4))) return TpPair::failure(err,"head KV workspace");
            for (int l=0;l<40;l++) for (int j:{0,1}) {
                const std::string name="blk."+std::to_string(l)+(j?".attn_output_a.weight":".attn_q_b.weight");
                const auto i=pack.tensors.find(name);
                const size_t cols=j?kAttnGroupIn:kAttnQRank, rows=j?O:Q;
                const size_t size=rows*TpPair::bytes((int)cols);
                if (i==pack.tensors.end() || i->second.type!=8 || i->second.bytes!=2*size ||
                    i->second.shape!=std::vector<uint64_t>{cols,2*rows})
                    return TpPair::failure(err,"head matrix shape");
                void*& w=j?x.oa[l]:x.qb[l];
                if (!rank.alloc(w,size)) return TpPair::failure(err,"head matrix allocation");
                core::LoadItem it;
                it.file=file; it.dev=w; it.device=rank.dev; it.off=i->second.offset+r*size; it.bytes=size;
                plan.add(it);
                pair.names_.insert(name);
            }
        }
        return true;
    }
    bool prompt(int il,int ks,int ratio,int64_t p0,bool first,const MqaArgs& args,const void* qr8,float* out,
                void* stream,std::string& err) {
        const int n=args.n_tokens;
        if (n<1 || n>Cap || p0<0 || p0+n>MaxPos || args.win_type!=LatentType::Fp8 ||
            args.win_cap>Cap+kWindow || (ratio && (args.n_sel!=kTopK || args.comp_type!=LatentType::Fp4)))
            return TpPair::failure(err,"requires FP8 KV and 1M or smaller context");
        reads+=n;
        return both(n,true,out,(cudaStream_t)stream,[&](int r,float* dst,cudaStream_t s) {
            auto a=args;
            const void* q8=qr8;
            a.prompt_heads=H; a.q=side[r].q; a.out=side[r].a; a.sinks+=r*H;
            if (r) {
                const auto pull=[&](void* to,const void* from,size_t bytes) {
                    return !bytes || cudaMemcpyPeerAsync(to,pair.rank_[1].dev,from,pair.rank_[0].dev,bytes,s)==cudaSuccess;
                };
                if (!pull(pair.rank_[1].q,qr8,prefill::mmq::q8_bytes(n,kAttnQRank)) ||
                    !pull(win,a.win,a.win_cap*kWinRowBytes) || !pull(pos,a.pos,n*4) ||
                    !pull(pos+n,a.win_start,n*4) || !pull(pos+2*n,a.win_n,n*4)) return false;
                q8=pair.rank_[1].q;
                a.win=win; a.pos=pos; a.win_start=pos+n; a.win_n=pos+2*n;
                if (ratio) {
                    if (!pull(sel,a.sel,n*kTopK*4) || !pull(pos+3*n,a.comp_limit,n*4)) return false;
                    // A new source refreshes the entire prefix even when an idle slot
                    // restored different contents into the same virtual address.
                    if (source!=a.comp || (first && (il==ks || last+1!=il))) visible=0;
                    const int64_t end=(p0+n)/ratio;
                    if (end>visible) {
                        const size_t off=visible*kCompRowBytes, size=(end-visible)*kCompRowBytes;
                        if (!pull(comp+off,(const uint8_t*)a.comp+off,size)) return false;
                        copied+=size; visible=end;
                    }
                    last=il; source=a.comp;
                    a.comp=comp; a.comp_limit=pos+3*n; a.sel=sel;
                }
            }
            query(r,il,n,q8,a.pos,a.rope,true,s);
            sparse_mqa_tc(a,nullptr,s);
            output(r,il,n,true,dst,s);
            return true;
        },err);
    }
    bool decode(int il,const MqaBatchArgs& args,const void* qr8,float* out,void* stream,std::string& err) {
        const int n=args.n_rows;
        if (n<1 || n>kAttnMaxRows || args.win_type!=LatentType::Fp8 || args.n_sel>kTopK)
            return TpPair::failure(err,"requires FP8 decode cache");
        ++writes;
        source=nullptr;
        tp_decode_keys(args,win,comp,pos,sel,stream);
        return both(n,false,out,(cudaStream_t)stream,[&](int r,float* dst,cudaStream_t s) {
            auto a=args;
            a.heads=H; a.q=side[r].q; a.xq_out=side[r].aq; a.sinks+=r*H;
            const void* q8=qr8;
            if (r) {
                kernels::copy_from_mapped((float*)pair.rank_[1].q,(const float*)qr8,
                                          kernels::native_q8_1_bytes(kAttnQRank,n)/4,s);
                q8=pair.rank_[1].q;
                a.win_cap=kWindow; a.qpos=pos; a.pos_stride=1; a.n_segs=n; a.sel=a.n_sel?sel:nullptr;
                for (int i=0;i<n;++i) {
                    a.row_seg[i]=(uint8_t)i; a.row_local[i]=0;
                    a.seg[i]={win+i*kWindow*kWinRowBytes,comp+i*kTopK*kCompRowBytes,pos+kAttnMaxRows+4*i};
                }
            }
            query(r,il,n,q8,a.qpos,a.rope,false,s);
            sparse_mqa_batch(a,kMaxT,side[r].ws,s);
            output(r,il,n,false,dst,s);
            return true;
        },err);
    }
};
} // namespace basalt::models::deepseek41
