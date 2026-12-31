// Link this driver unchanged to each of the two CPU libraries. Only the timed
// start/finish calls use 22 workers. Neither the GPU nor the server is needed.
#include "models/deepseek41/pack.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>
using namespace basalt;
using namespace basalt::models::deepseek41;
namespace cpu=basalt::kernels::cpu;
constexpr int D=5120,F=2304,W=22,Sets=4,Jobs=8;
using Clock=std::chrono::steady_clock;

static void need(bool ok,const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main(int argc,char** argv) try {
    need(argc==2,"expected pack");
    Pack pack;
    std::string err;
    need(open_pack(argv[1],pack,err),err);
    need(pack.experts.size()==40 && pack.geo.n_embd==D && pack.geo.n_ff_exp==F &&
         pack.geo.n_expert==384 && pack.geo.clamp_exp.size()==40,"geometry");
    std::ifstream file(pack.experts_range.path,std::ios::binary);
    cpu::ExpertPool pool(W);
    std::mt19937 rng(12141230);
    for (int il:{6,11,25,38}) {
        const auto& e=pack.experts[il];
        cpu::NativeFmt f;
        need(cpu::native_fmt(e.gu_type,e.d_type,D,F,f,err,pack.geo.clamp_exp[il]),err);
        need(cpu::native_fp16_split(f,(il&1)?1024:1280,err),err);
        need(!e.has_per_expert() && e.blob_bytes==f.bytes,"layout");
        std::vector<uint8_t> blobs(f.bytes*Jobs*Sets);
        std::vector<float> ref(Sets*Jobs*2*D),out(ref.size());
        uint16_t act[2][D];
        cpu::ExpertJobMulti jobs[Sets][Jobs];
        for (int t=0;t<2;++t) {
            float x[D];
            for (auto& v:x) v=(int(rng()%4096)-2048)/2048.f;
            cpu::native_quant_act(f,x,act[t]);
        }
        for (int i=0;i<Jobs*Sets;++i) {
            const int id=(il*13+i*47)%384;
            auto* p=blobs.data()+i*f.bytes;
            file.seekg(pack.experts_range.offset+e.offset+id*f.bytes);
            file.read(reinterpret_cast<char*>(p),f.bytes);
            need(bool(file),"read expert");
            auto& j=jobs[i/Jobs][i%Jobs];
            j.blob=p;
            for (int t=0;t<2;++t) {
                float ff[F],*fp=ff,*op=ref.data()+(i*2+t)*D;
                uint16_t h[F];
                const void* hp=h;
                j.nact[t]=act[t];
                j.out[t]=out.data()+(i*2+t)*D;
                cpu::native_gu_rows(f,p,&j.nact[t],1,&fp,0,F);
                cpu::native_quant_h(f,ff,h);
                cpu::native_down_rows(f,p,&hp,1,&op,0,D);
                for (int d=0;d<D;++d) need(std::isfinite(op[d]),"reference");
            }
        }
        // Pass all reference bits to the parent through stdout. Persist only a hash.
        need(std::fwrite(ref.data(),sizeof(float),ref.size(),stdout)==ref.size(),"write");
        for (int nt:{1,2}) for (int n:{1,4,8}) {
            for (auto& set:jobs) for (auto& j:set) j.nt=nt;
            need(pool.workers()==W && pool.active_workers()==W,"workers");
            std::fprintf(stderr,"POOL %d %d %d %d %d %d",il,int(e.gu_type),int(e.d_type),W,nt,n);
            for (int r=-1;r<9;++r) {
                std::memset(out.data(),255,out.size()*sizeof(float));
                const auto start=Clock::now();
                for (int b=0;b<Sets;++b) {
                    if (pool.start_split_multi_native(f,jobs[b],n)) pool.finish_split_multi_native();
                    else throw std::runtime_error("synchronous fallback");
                }
                const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                for (int b=0;b<Sets;++b) for (int j=0;j<n;++j) {
                    const int pos=(b*Jobs+j)*2*D;
                    need(!std::memcmp(out.data()+pos,ref.data()+pos,nt*D*sizeof(float)),"pool mismatch");
                }
                if (r>=0) std::fprintf(stderr," %lld",(long long)ns);
            }
            std::fprintf(stderr,"\n");
        }
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr,"FAILED %s\n",ex.what());
    return 1;
}
