// DeepSeek 1214 native routed experts. The RAM tier owns the sole complete
// copy. Decode requires a pair of shards or the original CPU expert. Prompt
// products can also use a longer prefix of local shards on the peer.
#pragma once
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41 {

class TpRoutes {
    friend struct RouteProbe;
    using Layout=kernels::NativeExpertLayout;
    using Tier=core::ExpertTier;
    static constexpr int L=40, N=384, K=6, D=5120, F=2304, Max=16384;
    static constexpr int B=TpGather::Count, Page=4, MaxCache=96;
    static constexpr int Tail=40, MaxMapped=MaxCache+Tail;
    static constexpr int Front=20;
    static constexpr int Lead=2*B, LeadRows=8192;
    static constexpr size_t MiB=1ull<<20;
    struct Shape {
        Layout whole{}, shard{};
        TpGather gather{};
        size_t offset=0;
    };
    struct Order {
        int tok[Max*K], dst[Max*K];
    };
    struct Rank {
        int dev=-1;
        Shape shape[L]{};
        const uint8_t* source[L][N]{};
        // Only the local rank reads its weight shards. A peer-visible cudaMalloc
        // for these pages can exhaust the peer mapping before the prompt fits.
        // Keep stable addresses and map physical storage for the live prefix.
        size_t page_bytes=0, stride=0;
        uint8_t* base=nullptr;
        std::vector<unsigned long long> pages;
        cudaStream_t copy=nullptr, run=nullptr;
        cudaEvent_t ready=nullptr, uploaded=nullptr, filled[2]{}, used[2]{};
        // A separate, device-local buffer lets both ordinary banks keep
        // streaming misses when a prediction was wrong.
        cudaEvent_t prefetched=nullptr, consumed=nullptr;
        uint8_t* ahead=nullptr;
        uint64_t ahead_bytes=0;
        unsigned long long ahead_handle=0;
        std::vector<void*> buffers;
        uint8_t* bank[2]{};
        uint8_t* spare[L][N]{};
        bool extended=false;
        int used_extra[Front]{};
        // Four additional complete shards per active layer in each page.
        // The corresponding late-layer weights are untouched in pinned RAM.
        uint8_t* claim(int il,int slot) {
            if (!extended || il>=Front || used_extra[il]>=Page*(int)pages.size()) return nullptr;
            const int i=used_extra[il]++;
            const auto& f=shape[il];
            return spare[il][slot]=base+(i/Page)*stride+shape[Front].offset+f.offset+(i%Page)*f.shard.bytes;
        }
        uint8_t* down_stage=nullptr;
        Order* order=nullptr;
        void *xq=nullptr, *input=nullptr, *mid=nullptr, *scratch=nullptr;
        float *gu=nullptr, *rows=nullptr, *partial=nullptr, *weights=nullptr;
        int *identity=nullptr, *plan=nullptr;
        std::unique_ptr<prefill::mmq::Context> mmq;

        template<class T> bool alloc(T*& out,size_t bytes) {
            void* p=nullptr;
            if (cudaMalloc(&p,bytes)!=cudaSuccess) return false;
            out=static_cast<T*>(p);
            buffers.push_back(p);
            return true;
        }
        bool grow() {
            if (!base || pages.size()>=MaxMapped/Page) return false;
            const auto h=core::vmm::map(base+pages.size()*stride,stride);
            if (!h) return false;
            pages.push_back(h);
            return true;
        }
        bool trim(size_t count) {
            while (pages.size()>count) {
                if (!core::vmm::unmap(base+(pages.size()-1)*stride,stride,pages.back())) return false;
                pages.pop_back();
            }
            return true;
        }
        ~Rank() {
            if (dev<0) return;
            core::OnDevice here(dev);
            // The primary rank also uses the caller's stream.
            if (base) {
                cudaDeviceSynchronize();
                if (trim(0)) core::vmm::release_range(base,stride*(MaxMapped/Page));
            }
            if (ahead && (!ahead_handle || core::vmm::unmap(ahead,ahead_bytes,ahead_handle)))
                core::vmm::release_range(ahead,ahead_bytes);
            if (copy) cudaStreamSynchronize(copy);
            if (run) cudaStreamSynchronize(run);
            mmq.reset();
            for (auto e:{ready,uploaded,filled[0],filled[1],used[0],used[1],prefetched,consumed}) if (e) cudaEventDestroy(e);
            for (auto s:{copy,run}) if (s) cudaStreamDestroy(s);
            for (auto p:buffers) cudaFree(p);
        }
        // The source is pinned and UVA-mapped. Only the cold prompt path
        // uses the copy engine; decode graphs and resident pages stay intact.
        bool stage(TpGather g,int n,int mode) {
            if (mode==0) tp_gather(g,n,copy);
            else if (mode==1) tp_gather_small(g,n,copy);
            else {
                const size_t full=(size_t)D*g.pitch;
                for (int j=0;j<n;++j) {
                    const auto* src=g.src[j];
                    auto* dst=g.dst[j];
                    if (cudaMemcpyAsync(dst,src+g.offset,g.half,cudaMemcpyHostToDevice,copy)!=cudaSuccess ||
                        cudaMemcpyAsync(dst+g.half,src+g.up+g.offset,g.half,cudaMemcpyHostToDevice,copy)!=cudaSuccess)
                        return false;
                    g.dst[j]=dst+2*g.half;
                    if (mode==2) {
                        if (cudaMemcpy2DAsync(g.dst[j],g.width,src+g.down+g.col,g.pitch,g.width,D,
                                              cudaMemcpyHostToDevice,copy)!=cudaSuccess) return false;
                    } else {
                        if (!down_stage || mode!=3) return false;
                        auto* local=down_stage+(size_t)j*full;
                        if (cudaMemcpyAsync(local,src+g.down,full,cudaMemcpyHostToDevice,copy)!=cudaSuccess) return false;
                        g.src[j]=local;
                    }
                }
                if (mode==3) {
                    // Down rows are short and strided. Transfer them in one
                    // contiguous DMA per expert, then compact on the device.
                    // One scratch slab suffices: all copies use the same stream.
                    g.half=g.down=0;
                    tp_gather(g,n,copy);
                }
            }
            return cudaGetLastError()==cudaSuccess;
        }
        bool init(int device,int r,const Pack& pack,int cap,bool slab,bool prefetch=false) {
            namespace mq=basalt::prefill::mmq;
            dev=device;
            core::OnDevice here(dev);
            mmq=std::make_unique<mq::Context>();
            size_t largest=0,down_max=0;
            for (int il=0;il<L;++il) {
                const auto& e=pack.experts[il];
                if (e.has_per_expert()) return false;
                const int width=((il&1)==r)?1280:1024;
                auto& f=shape[il];
                auto& a=f.whole; auto& b=f.shard;
                a=kernels::native_expert_layout(e.gu_type,e.d_type,D,F);
                b=kernels::native_expert_layout(e.gu_type,e.d_type,D,width);
                if (!kernels::native_expert_supported(e.gu_type,e.d_type,D,width) ||
                    !mq::fits(e.gu_type,2*width) || !mq::fits(e.d_type,D) ||
                    mq::read_past_bytes(e.gu_type,D) || mq::read_past_bytes(e.d_type,width) ||
                    a.bytes!=e.blob_bytes || a.bytes!=a.down_off+D*a.d_row ||
                    b.bytes!=b.down_off+D*b.d_row || b.d_row*F!=a.d_row*width ||
                    b.up_off%16 || b.d_row%2 || a.d_row%2 || b.bytes%256) return false;
                auto& g=f.gather;
                g.up=(int)a.up_off; g.down=(int)a.down_off;
                g.half=(int)b.up_off; g.offset=r?g.up-g.half:0;
                g.pitch=(int)a.d_row; g.width=(int)b.d_row; g.col=r?g.pitch-g.width:0;
                f.offset=page_bytes;
                page_bytes+=Page*b.bytes;
                largest=std::max(largest,(size_t)b.bytes);
                down_max=std::max(down_max,(size_t)D*a.d_row);
            }
            const auto g=core::vmm::supported()?core::vmm::granularity():0;
            if (!g || !page_bytes || g>SIZE_MAX-page_bytes) return false;
            stride=(page_bytes+g-1)/g*g;
            if (stride>SIZE_MAX/(MaxMapped/Page)) return false;
            pages.reserve(MaxMapped/Page);
            base=core::vmm::reserve(stride*(MaxMapped/Page));
            if (!base) return false;
            if (prefetch) {
                ahead_bytes=(Lead*largest+g-1)/g*g;
                ahead=core::vmm::reserve(ahead_bytes);
                if (!ahead || !(ahead_handle=core::vmm::map(ahead,ahead_bytes)) ||
                    cudaEventCreateWithFlags(&prefetched,cudaEventDisableTiming)!=cudaSuccess ||
                    cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming)!=cudaSuccess) return false;
            }
            for (auto ep:{&ready,&uploaded,&filled[0],&filled[1],&used[0],&used[1]})
                if (cudaEventCreateWithFlags(ep,cudaEventDisableTiming)!=cudaSuccess) return false;
            if (cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess ||
                cudaStreamCreateWithFlags(&run,cudaStreamNonBlocking)!=cudaSuccess) return false;
            const size_t entries=(size_t)cap*K;
            if (!alloc(order,sizeof(Order)) || !alloc(xq,mq::q8_bytes(cap,D)) ||
                !alloc(input,mq::q8_bytes(cap,D)) || !alloc(mid,mq::q8_bytes(cap,1280)) ||
                !alloc(gu,(size_t)cap*2560*4) || !alloc(identity,entries*4) ||
                !alloc(plan,3072*4) || !alloc(scratch,kernels::native_expert_scratch_bytes(64*K,1280)) ||
                !alloc(partial,(size_t)cap*D*4) || !alloc(weights,entries*4) ||
                !alloc(bank[0],B*largest) || !alloc(bank[1],B*largest) ||
                (slab && !alloc(down_stage,B*down_max)) ||
                (r && !alloc(rows,entries*D*4))) return false;
            mq::iota(identity,entries,run);
            return cudaStreamSynchronize(run)==cudaSuccess;
        }
        uint8_t* at(int il,int index) const {
            if (index<0 || (size_t)(index/Page)>=pages.size()) return nullptr;
            const auto& f=shape[il];
            return base+(index/Page)*stride+f.offset+(index%Page)*f.shard.bytes;
        }
        uint8_t* prompt_at(int il,int slot) const {
            if (extended && spare[il][slot]) return spare[il][slot];
            return at(il,slot);
        }
    } a[2];
    int id[L][N]{}, index[L][N]{}, capacity=Max, transfer=0;
    // Keep the launch order fixed even when a slot acquires a new owner.
    int profile[L][N]{};
    unsigned age[L]{}, frequency[L][N]{};
    bool adaptive=false, incomplete=false, early=false;
    bool prefetch=false;
    // Zero means absent. Keep the previous non-empty choices per layer
    // only as a hint; actual router IDs always select every product.
    bool seen_last[L][N]{};
    int preview[N]{}, pending_layer=-1, pending_rows=0;
    int64_t predicted=0, reused=0;
    int64_t promotions=0, early_layers=0, early_rows=0;
    float clamp[L]{};
    Order* order=nullptr;
    int64_t hits=0, misses=0, prompt_rows=0, cold=0;
    uint64_t start_floor=0;
    bool budget=false;
    bool asymmetric=false, decode_pages=false;
    int base_pages=0, active_windows=0;
    uint64_t reserve_bytes=0;
    int displaced_slot=-1;
    bool direct_return=false;
    int scratch_limit=0;
    int64_t staged=0;
    bool allow_front=false;
    prefillp::Dims prompt_dims{};

    static bool fail(std::string& err,const char* reason) {
        err=std::string("deepseek41 TP routes: ")+reason;
        const auto e=cudaGetLastError();
        if (e!=cudaSuccess) err+=": "+std::string(cudaGetErrorString(e));
        return false;
    }
    // The host has the distinct expert IDs for this layer. Never replace
    // one of those hits. Admit at most one repeated miss, with two more
    // observations than the victim, and halve history every 16 windows.
    int candidate(int il,const Tier::Lookup& lk) {
        displaced_slot=-1;
        const int width=Page*(int)a[0].pages.size();
        if (!adaptive || !width) return -1;
        auto& f=frequency[il];
        if ((++age[il]&15)==0) for (auto& score:f) score>>=1;
        bool live[MaxMapped]{};
        int incoming=-1;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i]) {
            const int e=lk.experts[i], slot=index[il][e];
            ++f[e];
            if (slot<width) live[slot]=true;
            else if (incoming<0 || f[e]>f[incoming]) incoming=e;
        }
        if (incoming<0 || f[incoming]<2) return -1;
        int victim=-1;
        for (int i=width-1;i>=0;--i)
            if (!live[i] && (victim<0 || f[id[il][i]]<f[victim])) victim=id[il][i];
        if (victim<0 || f[incoming]<f[victim]+2) return -1;
        if (a[1].at(il,index[il][incoming])) displaced_slot=index[il][incoming];
        std::swap(id[il][index[il][victim]],id[il][index[il][incoming]]);
        std::swap(index[il][victim],index[il][incoming]);
        return incoming;
    }
    // Both ranks keep the same expert permutation. Grow before trimming, so
    // failed allocations can't discard the previous mapping on either rank.
    bool pages(int left,int right,std::string& err,bool restoring=false) {
        const int old[2]={(int)a[0].pages.size(),(int)a[1].pages.size()};
        const int target[2]={left,right};
        if (left<0 || left>(decode_pages?MaxMapped:MaxCache)/Page || right<left ||
            right>MaxMapped/Page || right>left+Tail/Page)
            return fail(err,"invalid expert page counts");
        bool ok=true;
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            while (ok && (int)x.pages.size()<target[r]) {
                int start=Page*(int)x.pages.size();
                if (!x.grow()) { ok=false; break; }
                for (int il=0;il<L;++il) {
                    auto g=x.shape[il].gather;
                    for (int j=0;j<Page;++j) {
                        g.src[j]=x.source[il][id[il][start+j]];
                        g.dst[j]=x.at(il,start+j);
                    }
                    tp_gather(g,Page,x.copy);
                }
            }
        }
        for (auto& x:a) {
            core::OnDevice here(x.dev);
            if (cudaStreamSynchronize(x.copy)!=cudaSuccess || cudaGetLastError()!=cudaSuccess) ok=false;
        }
        bool released=true;
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            if (!x.trim(ok?target[r]:old[r])) released=false;
        }
        if (!released) {
            if (restoring || !pages(old[0],old[1],err,true)) {
                incomplete=true;
                return fail(err,"expert cache rollback failed");
            }
        }
        if (!released || !ok) return fail(err,"paired cache resize failed");
        return true;
    }
public:
    ~TpRoutes() {
        if (order) {
            for (auto& x:a) if (x.uploaded) {
                core::OnDevice here(x.dev);
                cudaEventSynchronize(x.uploaded);
            }
            cudaFreeHost(order);
        }
        basalt::log::info("basalt deepseek41","TP routed prompt entries %lld cold experts %lld decode hits %lld RAM %lld",
                          (long long)prompt_rows,(long long)cold,(long long)hits,(long long)misses);
        if (adaptive) basalt::log::info("basalt deepseek41","TP paired admissions %lld",(long long)promotions);
        if (scratch_limit) basalt::log::info("basalt pilot","TP decode scratch %d staged %lld",scratch_limit,(long long)staged);
        if (early) basalt::log::info("basalt deepseek41","TP early exchange layers %lld rows %lld",
                                      (long long)early_layers,(long long)early_rows);
        if (prefetch) basalt::log::info("basalt deepseek41","TP prefetch total %lld used %lld mapped %llu %llu",
                    (long long)predicted,(long long)reused,(unsigned long long)a[0].ahead_bytes,
                    (unsigned long long)a[1].ahead_bytes);
    }
    bool init(const Pack& pack,int left,int right,std::string& err,int cap=Max) {
        if (pack.geo.n_expert!=N || pack.geo.n_used!=K || pack.geo.n_ff_exp!=F || pack.geo.n_embd!=D ||
            pack.experts.size()!=L || pack.geo.clamp_exp.size()!=L || cap<64 || cap>Max)
            return fail(err,"unsupported geometry");
        capacity=cap;
        std::copy_n(pack.geo.clamp_exp.data(),L,clamp);
        const char* policy=std::getenv("BASALT_DS41_TP_TRANSFER");
        if (policy) {
            if (*policy<'0' || *policy>'3' || policy[1]) return fail(err,"invalid transfer mode");
            transfer=*policy-'0';
        }
        const auto* adapt=std::getenv("BASALT_DS41_TP_ADAPT");
        adaptive=adapt && std::strcmp(adapt,"1")==0;
        const auto* ahead=std::getenv("BASALT_DS41_TP_EARLY");
        early=ahead && std::strcmp(ahead,"1")==0;
        const auto* lead=std::getenv("BASALT_DS41_TP_PREFETCH");
        prefetch=lead && std::strcmp(lead,"1")==0;
        const auto* push=std::getenv("BASALT_DS41_TP_RETURN");
        direct_return=push && std::strcmp(push,"1")==0;
        if (const auto* value=std::getenv("BASALT_DS41_TP_FETCH")) {
            if (*value<'0' || *value>'6' || value[1]) return fail(err,"invalid decode fetch limit");
            scratch_limit=*value-'0';
        }
        if (prefetch && (transfer!=2 || !early || !adaptive))
            return fail(err,"prefetch requires pitched DMA, early exchange and adaptive placement");
        if (!a[0].init(left,0,pack,cap,transfer==3,prefetch) || !a[1].init(right,1,pack,cap,transfer==3,prefetch) ||
            cudaHostAlloc(&order,sizeof(Order),cudaHostAllocPortable)!=cudaSuccess)
            return fail(err,"unsupported native layout, VMM or workspace allocation");
        return true;
    }
    bool attach(Tier& tier,const prefillp::Dims& dims,std::string& err) {
        if (tier.peer()) return fail(err,"whole-expert peer still active");
        const char* fit=std::getenv("BASALT_DS41_TP_BUDGET");
        budget=fit && std::strcmp(fit,"1")==0;
        const char* extra=std::getenv("BASALT_DS41_TP_ASYM");
        asymmetric=extra && std::strcmp(extra,"1")==0;
        const auto* front=std::getenv("BASALT_DS41_TP_FRONT");
        allow_front=front && std::strcmp(front,"1")==0;
        if (allow_front && !asymmetric) return fail(err,"front cache requires asymmetric placement");
        const auto* grow=std::getenv("BASALT_DS41_TP_DECODE_PAGES");
        decode_pages=grow && std::strcmp(grow,"1")==0;
        if (decode_pages && !asymmetric) return fail(err,"decode pages require asymmetric placement");
        if (asymmetric && (!budget || prefetch || transfer!=2))
            return fail(err,"asymmetric cache requires paired budget, pitched DMA and no prefetch");
        if (budget && (!dims.paired_routes || capacity!=prefillp::kMaxChunk || !dims.native_experts ||
                       dims.stq_dq_bytes || !adaptive || !early))
            return fail(err,"paired budget requires native 16K routes with early exchange and adaptive placement");
        prompt_dims=dims;
        start_floor=tier.free_floor();
        for (int il=0;il<L;++il) {
            bool seen[N]{};
            for (int i=0;i<N;++i) {
                int e=tier.ranked(il,i);
                if (e<0 || e>=N || seen[e]) return fail(err,"invalid ranking");
                seen[e]=true; profile[il][i]=id[il][i]=e; index[il][e]=i;
            }
        }
        for (auto& x:a) {
            core::OnDevice here(x.dev);
            for (int il=0;il<L;++il) for (int e=0;e<N;++e) {
                const uint8_t* host=tier.pinned_blob(il,e);
                cudaPointerAttributes attr{};
                if (!host || cudaPointerGetAttributes(&attr,host)!=cudaSuccess || !attr.devicePointer ||
                    (transfer>=2 && attr.devicePointer!=host))
                    return fail(err,"all 384 expert sources must be CUDA mapped on both ranks");
                x.source[il][e]=static_cast<const uint8_t*>(attr.devicePointer);
            }
        }
        basalt::log::info("basalt deepseek41","TP cold transfer mode %d",transfer);
        return resize(tier,-1,err);
    }
    int64_t slots() const { return (int64_t)a[0].pages.size()*Page*L; }
    // The peer's longer prefix is already populated. During sustained
    // generation map the missing local halves in the idle prompt workspace
    // budget. Drop them before large reads and on KV pressure. The remaining
    // pages retain both their addresses and their current permutation.
    bool trim_decode(std::string& err) {
        active_windows=0;
        if (!decode_pages || (int)a[0].pages.size()<=base_pages) return true;
        if (incomplete || a[0].extended) return fail(err,"busy decode pages");
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain decode pages");
        }
        core::OnDevice here(a[0].dev);
        if (!a[0].trim(base_pages)) return fail(err,"trim decode pages");
        basalt::log::info("basalt pilot","TP decode trim %d",base_pages);
        return true;
    }
    bool prepare_decode(int il,std::string& err) {
        if (!restore_cache(err)) return false;
        if (!decode_pages || il!=0 || active_windows>=12 || ++active_windows!=12) return true;
        auto& z=a[0];
        core::OnDevice here(z.dev);
        size_t free=0,total=0;
        if (cudaMemGetInfo(&free,&total)!=cudaSuccess) return fail(err,"decode space");
        // Retain room for the short workspace, context growth and rounding
        // even if the decode began without a preceding short read.
        const auto keep=reserve_bytes+prefillp::chunk_bytes(prompt_dims,2048,2048)+768*MiB;
        if (free<keep+z.stride) return true;
        const int old=(int)z.pages.size();
        const int target=std::min((int)a[1].pages.size(),old+(int)((free-keep)/z.stride));
        if (target<=old) return true;
        const auto begin=std::chrono::steady_clock::now();
        bool ok=true;
        while ((int)z.pages.size()<target) {
            const int i=Page*(int)z.pages.size();
            if (!z.grow()) break;
            for (int l=0;l<L && ok;++l) {
                auto g=z.shape[l].gather;
                for (int k=0;k<Page;++k) {
                    g.src[k]=z.source[l][id[l][i+k]];
                    g.dst[k]=z.at(l,i+k);
                }
                ok=z.stage(g,Page,transfer);
            }
            if (!ok) break;
        }
        if (cudaStreamSynchronize(z.copy)!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess ||
            cudaGetLastError()!=cudaSuccess || free<keep) ok=false;
        if (!ok) {
            if (!z.trim(old)) { incomplete=true; return fail(err,"decode rollback"); }
            return fail(err,"decode extension");
        }
        basalt::log::info("basalt pilot","TP decode pages %d %zu free %zu us %lld",old,z.pages.size(),free,
            (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
        return true;
    }
    // Only the 1214 compressor skip guarantees these pages are idle. The
    // first use populates each extra slot on the ordinary cold-copy stream.
    bool prompt_cache(int layers,int rows,int64_t left,std::string& err) {
        if (incomplete) return fail(err,"incomplete paired cache");
        if (!allow_front) return true;
        if (layers!=Front || rows!=Max) return restore_cache(err);
        if (a[0].extended || left<3*Max) return true;
        for (auto& z:a) {
            if (2*z.shape[Front].offset>z.page_bytes) return fail(err,"insufficient late-layer storage");
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain before prompt cache");
        }
        for (auto& z:a) z.extended=true;
        return true;
    }
    bool restore_cache(std::string& err) {
        if (!a[0].extended) return !incomplete || fail(err,"incomplete paired cache");
        // This is a chunk boundary. Drain both ranks even on cancellation;
        // a failed restore must never expose an aliased decode pointer.
        const auto begin=std::chrono::steady_clock::now();
        incomplete=true;
        int borrowed[2]{};
        for (int r:{0,1}) {
            auto& z=a[r];
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain before cache restore");
            for (int n:z.used_extra) borrowed[r]+=n;
        }
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            for (int il=Front;il<L;++il) {
                const int width=Page*(int)z.pages.size();
                for (int i=0;i<width;i+=B) {
                    auto g=z.shape[il].gather;
                    const int count=std::min(B,width-i);
                    for (int j=0;j<count;++j) {
                        g.src[j]=z.source[il][id[il][i+j]];
                        g.dst[j]=z.at(il,i+j);
                        if (!g.src[j] || !g.dst[j]) return fail(err,"missing late-layer source");
                    }
                    if (!z.stage(g,count,transfer)) return fail(err,"late-layer restore");
                }
            }
        }
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            if (cudaStreamSynchronize(z.copy)!=cudaSuccess) return fail(err,"late-layer fence");
        }
        for (auto& z:a) {
            for (auto& row:z.spare) std::fill_n(row,N,nullptr);
            std::fill_n(z.used_extra,Front,0);
            z.extended=false;
        }
        incomplete=false;
        basalt::log::info("basalt pilot","TP front restored %d %d us %lld",borrowed[0],borrowed[1],
            (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
        return true;
    }
    // Report paired admissions separately; only pre-existing slots are hits.
    model::ModelSession::ExpertCounts counts() const { return {hits,hits+misses+promotions+staged,promotions+staged,0,0}; }
    std::vector<model::ModelSession::CardExperts> cards() const {
        return {{a[0].dev,slots(),a[0].pages.size()*a[0].stride},
                {a[1].dev,(int64_t)a[1].pages.size()*Page*L,a[1].pages.size()*a[1].stride}};
    }
    bool resize(Tier& tier,int64_t mib,std::string& err) {
        if (incomplete || pending_layer!=-1) return fail(err,"expert work pending");
        if (!restore_cache(err)) return false;
        const uint64_t previous=tier.free_floor()/MiB;
        const int old=(int)a[0].pages.size();
        const int old_peer=(int)a[1].pages.size();
        if (mib>65536 || mib< -1) return fail(err,"invalid reserve");
        int target=MaxCache/Page;
        const uint64_t floor=mib<0?start_floor:(uint64_t)mib*MiB;
        const uint64_t keep[2]={budget?prefillp::paired_owner_keep(prompt_dims,floor):floor+12288*MiB,
                                floor+1536*MiB};
        uint64_t available[2]{},left[2]{};
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            size_t free=0,total=0;
            if (cudaDeviceSynchronize()!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess)
                return fail(err,"could not drain both ranks");
            // A fresh 16K prompt, the independently growing KV owner and dual indexer
            // must still fit. Never promise loaned bytes to a subsequent prefill.
            available[r]=free+x.pages.size()*x.stride;
            if (available[r]<keep[r]) target=-1;
            else target=std::min(target,(int)((available[r]-keep[r])/x.stride));
        }
        if (budget) basalt::log::info("basalt pilot",
            "TP budget floor %llu available %llu %llu keep %llu %llu pages %d %d",
            (unsigned long long)floor,(unsigned long long)available[0],(unsigned long long)available[1],
            (unsigned long long)keep[0],(unsigned long long)keep[1],old,target);
        if (target<0) return fail(err,"reserve exceeds reclaimable memory");
        const int peer=asymmetric?std::min(target+Tail/Page,(int)((available[1]-keep[1])/a[1].stride)):target;
        if (!pages(target,peer,err)) return false;
        if ((int)a[1].pages.size()!=peer || slots()!=target*Page*L)
            return fail(err,"wrong expert page count");
        tier.set_free_floor(mib);
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            size_t free=0,total=0;
            if (cudaMemGetInfo(&free,&total)!=cudaSuccess || free<tier.free_floor() ||
                (budget && free<keep[r])) {
                tier.set_free_floor(previous);
                if (!pages(old,old_peer,err)) { incomplete=true; err+=" during rollback"; return false; }
                return fail(err,"reserve lost after replan; restored both ranks");
            }
            left[r]=free;
        }
        base_pages=target;
        reserve_bytes=tier.free_floor();
        active_windows=0;
        if (budget) basalt::log::info("basalt pilot","TP budget left %llu %llu",
                                     (unsigned long long)left[0],(unsigned long long)left[1]);
        basalt::log::info("basalt deepseek41","TP routed 5+4 alternating, %d paired experts per layer, %lld MiB reserve",
                          target*Page,(long long)(tier.free_floor()/MiB));
        basalt::log::info("basalt deepseek41","TP pages %zu %zu bytes %zu %zu",
                          a[0].pages.size(),a[1].pages.size(),target*a[0].page_bytes,peer*a[1].page_bytes);
        basalt::log::info("basalt deepseek41","TP local VMM strides %zu %zu mapped %zu %zu",
                          a[0].stride,a[1].stride,target*a[0].stride,peer*a[1].stride);
        return true;
    }
    // Give the two independent PCIe links a bounded share of an overloaded
    // CPU window. A permanent admission consumes one transfer. Prefer jobs
    // with repeated rows, then ones with an existing peer half. These
    // scratch slots are never visible to the following layer or the LRU.
    void stage_misses(int il,Tier::Lookup& lk,const int* start,int load) {
        if (!scratch_limit) return;
        int count=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) count+=start[i+1]-start[i];
        if (count<9) return;
        const int fetch=std::min(scratch_limit,count/4)-(load>=0);
        for (int j=0;j<fetch;++j) {
            int best=-1,score=0;
            for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
                const int rank=2*(start[i+1]-start[i])+(a[1].at(il,index[il][lk.experts[i]])!=nullptr);
                if (rank>score) { score=rank; best=i; }
            }
            if (best<0) break;
            lk.dev[best]=a[0].bank[0]+j*a[0].shape[il].shard.bytes;
            lk.host[best]=nullptr;
            ++staged;
            --misses;
        }
    }
    int select(int il,Tier& tier,Tier::Lookup& lk,const int* start) {
        const int load=candidate(il,lk);
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i]) {
            const int e=lk.experts[i];
            lk.dev[i]=a[0].at(il,index[il][e]);
            lk.host[i]=lk.dev[i]?nullptr:tier.pinned_blob(il,e);
            if (e==load) ++promotions;
            else if (lk.dev[i]) ++hits;
            else ++misses;
        }
        stage_misses(il,lk,start,load);
        return load;
    }
    bool decode(int il,int T,const Tier::Lookup& lk,const int* start,const int* tok,const int* row,
                const void* q8,void* left_scratch,float* left,cudaStream_t st,std::string& err,int load=-1) {
        if (incomplete) return fail(err,"incomplete paired admission");
        if (a[0].extended) return fail(err,"prompt cache still active at decode");
        incomplete=load>=0;
        constexpr int M=64*K;
        if (T<1 || T>64 || lk.k<0 || lk.k>M || start[lk.k]>T*K)
            return fail(err,"invalid decode window");
        const kernels::PdlScope scope(false);
        int ng=0,ne=0,expert[M],bounds[M+1],dst[M],src[M];
        for (int i=0;i<lk.k;++i) if (lk.dev[i]) {
            bounds[ng]=ne;
            expert[ng++]=index[il][lk.experts[i]];
            for (int j=start[i];j<start[i+1];++j) {
                src[ne]=tok[j]; dst[ne++]=row[j];
            }
        }
        if (!ng) return !incomplete || fail(err,"empty paired admission");
        bounds[ng]=ne;
        const int b=2*ng,n=b+ng+1,d=n+1,t=d+ne;
        if (cudaEventRecord(a[0].ready,st)!=cudaSuccess) return fail(err,"decode fork");
        for (int r:{1,0}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            cudaStream_t s=r?x.run:st;
            if (r) {
                if (cudaStreamWaitEvent(s,a[0].ready)!=cudaSuccess) return fail(err,"decode wait");
                kernels::copy_from_mapped((float*)x.xq,(const float*)q8,kernels::native_q8_1_bytes(D,T)/4,s);
            }
            auto g=x.shape[il].gather;
            int uploads=0;
            if (load>=0) {
                // The preceding layer joined both streams before publishing
                // these IDs. Pack on each product's own stream. Both shards
                // become usable before this layer reads them, even on replay.
                g.src[0]=x.source[il][load];
                g.dst[0]=x.at(il,index[il][load]);
                if (!g.src[0] || !g.dst[0]) return fail(err,"missing paired admission");
                if (r && displaced_slot>=0) {
                    // The incoming expert used to occupy a peer-only slot.
                    // Move its victim there before replacing the paired copy.
                    auto* tail=x.at(il,displaced_slot);
                    if (!tail || tail==g.dst[0]) return fail(err,"lost peer-only slot");
                    copy_rows(reinterpret_cast<const float*>(g.dst[0]),reinterpret_cast<float*>(tail),
                              (int)(x.shape[il].shard.bytes/4),s);
                }
                ++uploads;
            }
            int plan[5*M+2];
            for (int j=0;j<ng;++j) {
                auto* w=x.at(il,expert[j]);
                if (!w) {
                    if (!scratch_limit || uploads>=scratch_limit) return fail(err,"missing paired expert");
                    w=g.dst[uploads]=x.bank[0]+uploads*x.shape[il].shard.bytes;
                    g.src[uploads]=x.source[il][id[il][expert[j]]];
                    if (!g.src[uploads++]) return fail(err,"missing scratch source");
                }
                std::memcpy(plan+2*j,&w,8);
            }
            if (uploads) {
                tp_gather_small(g,uploads,s);
                if (cudaPeekAtLastError()!=cudaSuccess) return fail(err,"paired admission copy");
            }
            std::memcpy(plan+b,bounds,(ng+1)*4);
            plan[n]=ng;
            std::memcpy(plan+d,dst,ne*4);
            std::memcpy(plan+t,src,ne*4);
            auto* p=x.plan;
            put_words(plan,p,t+ne,s);
            kernels::native_expert_grouped_clamped(x.shape[il].shard,clamp[il],(const unsigned long long*)p,
                p+b,p+n,p+d,p+t,ng,ne,r?x.xq:q8,r?x.scratch:left_scratch,r?x.rows:left,s);
            if (r && cudaEventRecord(x.ready,s)!=cudaSuccess) return fail(err,"decode signal");
        }
        if (cudaStreamWaitEvent(st,a[1].ready)!=cudaSuccess) return fail(err,"decode join");
        tp_reduce_rows(left,a[1].rows,a[0].plan+d,ne,st);
        if (cudaPeekAtLastError()!=cudaSuccess) return fail(err,"decode reduction");
        incomplete=false;
        displaced_slot=-1;
        return true;
    }
    // The shared expert queues up to 16 peer round trips on the same pair
    // of copy engines. Submit the routed inputs first, while the CPU waits
    // for the selected IDs. The previous layer has already joined both ranks
    // on st, and the peer consumes these buffers on its ordered run stream.
    bool exchange(int il,int T,const float* x,const float* w,cudaStream_t st,std::string& err) {
        namespace mq=basalt::prefill::mmq;
        if (incomplete || il<0 || il>=L || T<1 || T>capacity || !x || !w)
            return fail(err,"invalid prompt exchange");
        const kernels::PdlScope scope(false);
        const auto& el=a[0].shape[il].whole;
        mq::quantize(x,nullptr,a[0].xq,el.gu_type,D,D,T,st);
        if (cudaEventRecord(a[0].ready,st)!=cudaSuccess) return fail(err,"prompt fork");
        auto& z=a[1];
        core::OnDevice here(z.dev);
        if (cudaStreamWaitEvent(z.run,a[0].ready)!=cudaSuccess ||
            cudaMemcpyPeerAsync(z.xq,z.dev,a[0].xq,a[0].dev,mq::q8_bytes(T,D),z.run)!=cudaSuccess ||
            cudaMemcpyPeerAsync(z.weights,z.dev,w,a[0].dev,T*K*4,z.run)!=cudaSuccess)
            return fail(err,"prompt exchange");
        return true;
    }
    bool ahead(int T) const { return early && T>=2048; }
    // Queue likely cold shards on the two upload streams before attention.
    // Retain the profile order within each priority class. A fresh layer
    // has no history, so its first launch uses only the profile.
    bool prime(int il,int T,std::string& err) {
        if (!prefetch || T<LeadRows) return true;
        if (il<0 || il>=L || T>capacity || incomplete || pending_layer!=-1)
            return fail(err,"invalid prefetch");
        std::fill_n(preview,N,0);
        int choice[Lead], count=0;
        for (bool seen:{true,false}) {
            for (int i=0;i<N && count<Lead;++i) {
                const int e=profile[il][i];
                if (seen_last[il][e]!=seen || a[0].at(il,index[il][e])) continue;
                choice[count]=e;
                preview[e]=++count;
            }
        }
        if (count!=Lead) return fail(err,"insufficient prefetch candidates");
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            const auto& f=z.shape[il];
            if (cudaStreamWaitEvent(z.copy,z.consumed)!=cudaSuccess) return fail(err,"prefetch reuse");
            for (int j=0;j<Lead;j+=B) {
                auto g=f.gather;
                for (int k=0;k<B;++k) {
                    g.src[k]=z.source[il][choice[j+k]];
                    if (!g.src[k]) return fail(err,"missing prefetch source");
                    g.dst[k]=z.ahead+(j+k)*f.shard.bytes;
                }
                if (!z.stage(g,B,transfer)) return fail(err,"prefetch copy");
            }
            if (cudaEventRecord(z.prefetched,z.copy)!=cudaSuccess) return fail(err,"prefetch signal");
        }
        pending_layer=il;
        pending_rows=T;
        predicted+=count;
        return true;
    }
    bool prompt(int il,int T,const int* ids,const float* x,const float* w,float* left,float* out,
                cudaStream_t st,std::string& err,bool sent=false) {
        namespace mq=basalt::prefill::mmq;
        if (incomplete) return fail(err,"incomplete paired admission");
        if (a[0].extended && il>=Front) return fail(err,"late layer in prompt cache");
        if (il<0 || il>=L || T<1 || T>capacity) return fail(err,"invalid prompt size");
        const bool primed=pending_layer!=-1;
        if (primed && (pending_layer!=il || pending_rows!=T)) return fail(err,"wrong prefetched layer");
        const kernels::PdlScope scope(false);
        if (sent) {
            if (!ahead(T)) return fail(err,"unexpected early exchange");
            ++early_layers;
            early_rows+=T;
        } else if (!exchange(il,T,x,w,st,err)) return false;
        for (auto& rank:a) {
            core::OnDevice here(rank.dev);
            if (cudaEventSynchronize(rank.uploaded)!=cudaSuccess) return fail(err,"order reuse");
        }
        int count[N]{},start[N]{},next[N]{},used[N],nu=0,sum=0,fetches=0,remote_fetches=0;
        for (int i=0;i<T*K;++i) {
            if (ids[i]<0 || ids[i]>=N) return fail(err,"bad prompt expert");
            ++count[ids[i]];
        }
        for (int i=0;i<N;++i) {
            const int e=adaptive?profile[il][i]:id[il][i];
            if (!count[e]) continue;
            if (count[e]>capacity) return fail(err,"invalid routing multiplicity");
            used[nu++]=e; next[e]=start[e]=sum; sum+=count[e];
            if (!a[0].prompt_at(il,index[il][e])) ++fetches;
            if (!a[1].prompt_at(il,index[il][e])) ++remote_fetches;
        }
        int taken=0;
        if (primed) {
            for (int e=0;e<N;++e) {
                seen_last[il][e]=count[e]>0;
                if (preview[e] && count[e]) {
                    if (a[0].at(il,index[il][e])) return fail(err,"placement changed during prefetch");
                    ++taken;
                }
            }
            reused+=taken;
        }
        cold+=fetches;
        prompt_rows+=sum;
        static const bool trace=std::getenv("BASALT_DS41_TRACE")!=nullptr;
        if (trace) {
            basalt::log::info("basalt pilot","TP feed %d rows %d entries %d experts %d cold %d bytes %zu %zu",
                              il,T,sum,nu,fetches,fetches*a[0].shape[il].shard.bytes,remote_fetches*a[1].shape[il].shard.bytes);
            if (asymmetric) basalt::log::info("basalt pilot","TP peer cold %d rows %d loads %d",il,T,remote_fetches);
            if (primed) basalt::log::info("basalt pilot","TP prefetch %d rows %d issued %d used %d extra bytes %zu %zu",
                             il,T,Lead,taken,(Lead-taken)*a[0].shape[il].shard.bytes,(Lead-taken)*a[1].shape[il].shard.bytes);
            if (transfer==3)
                basalt::log::info("basalt pilot","TP extra down %d bytes %zu %zu",il,
                                  (size_t)fetches*D*a[1].shape[il].shard.d_row,
                                  (size_t)fetches*D*a[0].shape[il].shard.d_row);
        }
        for (int i=0;i<T*K;++i) {
            const int j=next[ids[i]]++;
            order->tok[j]=i/K; order->dst[j]=i;
        }
        for (int r:{1,0}) {
            auto& z=a[r];
            core::OnDevice here(z.dev);
            auto s=r?z.run:st;
            if (cudaMemcpyAsync(z.order->tok,order->tok,sum*4,cudaMemcpyHostToDevice,s)!=cudaSuccess ||
                cudaMemcpyAsync(z.order->dst,order->dst,sum*4,cudaMemcpyHostToDevice,s)!=cudaSuccess ||
                cudaEventRecord(z.uploaded,s)!=cudaSuccess) return fail(err,"prompt indices");
            const auto& f=z.shape[il];
            const auto& b=f.shard;
            bool wait_prefetch=primed;
            int turn=0;
            for (int j=0;j<nu;) {
                int q=0,n=0,peak=0,fetch=0;
                int bounds[B+1]{};
                const int buf=turn&1, offset=start[used[j]];
                auto g=f.gather;
                const uint8_t *gu[B],*down[B];
                bool use_prefetch=false;
                while (q<B && j<nu && n+count[used[j]]<=capacity) {
                    const int e=used[j++];
                    auto* p=z.prompt_at(il,index[il][e]);
                    if (primed && preview[e]) {
                        p=z.ahead+(preview[e]-1)*b.bytes;
                        use_prefetch=true;
                    }
                    if (!p) {
                        p=z.claim(il,index[il][e]);
                        if (!p) p=z.bank[buf]+fetch*b.bytes;
                        g.src[fetch]=z.source[il][e]; g.dst[fetch++]=p;
                    }
                    gu[q]=p; down[q]=p+b.down_off;
                    n+=count[e]; peak=std::max(peak,count[e]); bounds[++q]=n;
                }
                if (fetch) {
                    if (cudaStreamWaitEvent(z.copy,z.used[buf])!=cudaSuccess) return fail(err,"bank reuse");
                    if (!z.stage(g,fetch,transfer)) return fail(err,"cold shard upload");
                    if (cudaEventRecord(z.filled[buf],z.copy)!=cudaSuccess) return fail(err,"bank fill");
                    ++turn;
                }
                put_words(gu,z.plan,2*q,s);
                put_words(down,z.plan+2*q,2*q,s);
                put_words(bounds,z.plan+4*q,q+1,s);
                mq::gather_q8(z.xq,T,z.order->tok+offset,z.input,n,D,s);
                if (use_prefetch && wait_prefetch) {
                    if (cudaStreamWaitEvent(s,z.prefetched)!=cudaSuccess) return fail(err,"prefetch wait");
                    wait_prefetch=false;
                }
                if (fetch && cudaStreamWaitEvent(s,z.filled[buf])!=cudaSuccess) return fail(err,"bank wait");
                mq::Product p;
                p.type=b.gu_type; p.n=q; p.w_rows=p.ld_dst=2*b.n_ff; p.w_cols=D;
                p.w_ptrs=(const void* const*)z.plan; p.expert_bytes=b.bytes;
                p.xq=z.input; p.ids=z.identity; p.bounds=z.plan+4*q;
                p.total_rows=n; p.max_rows=peak; p.dst=z.gu;
                z.mmq->run(p,s);
                mq::swiglu_clamped_quantize(z.gu,nullptr,z.mid,b.d_type,n,b.n_ff,clamp[il],s);
                p.type=b.d_type; p.w_rows=p.ld_dst=D; p.w_cols=b.n_ff;
                p.w_ptrs=(const void* const*)(z.plan+2*q);
                p.xq=z.mid; p.ids=z.order->dst+offset; p.dst=r?z.rows:left;
                z.mmq->run(p,s);
                // An all-resident group touches neither bank. Do not make
                // cold copies wait for its products before reusing a bank.
                if (fetch && cudaEventRecord(z.used[buf],s)!=cudaSuccess) return fail(err,"bank signal");
            }
            if (primed && cudaEventRecord(z.consumed,s)!=cudaSuccess) return fail(err,"prefetch consumed");
            // Publish the remote sum directly into the owner's peer-visible
            // buffer. Its event still precedes the primary's FP32 addition.
            float* dst=r?(direct_return?a[0].partial:z.partial):out;
            weighted_sum_tokens(r?z.rows:left,z.identity,r?z.weights:w,T,K,D,dst,s);
            if (r && !direct_return && cudaMemcpyPeerAsync(a[0].partial,a[0].dev,z.partial,z.dev,(size_t)T*D*4,s)!=cudaSuccess)
                return fail(err,"prompt partial");
            if (r && cudaEventRecord(z.ready,s)!=cudaSuccess) return fail(err,"prompt signal");
        }
        if (cudaStreamWaitEvent(st,a[1].ready)!=cudaSuccess) return fail(err,"prompt join");
        kernels::add_inplace(out,a[0].partial,(int64_t)T*D,st);
        pending_layer=-1;
        return cudaGetLastError()==cudaSuccess || fail(err,"prompt reduction");
    }
};
} // namespace basalt::models::deepseek41
