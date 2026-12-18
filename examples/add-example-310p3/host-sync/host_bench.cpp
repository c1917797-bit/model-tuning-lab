// Diagnostic microbenchmark. Only wall_us measures a completed synchronous call.
// The batch path gives each of the 8 operations its own executor, output and workspace.
#include "fixed_add.hpp"
#include <sys/resource.h>
#include <sched.h>
#include <time.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <vector>
#include <cmath>
using namespace add310;
using std::string;
#define OK(call) check((call),#call)
static long long ns(clockid_t id=CLOCK_MONOTONIC_RAW) {
    timespec t{};
    if(clock_gettime(id,&t)) throw std::runtime_error("clock");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
struct Pin {
    cpu_set_t old{};
    bool changed=false;
    Pin(int cpu) {
        if(cpu<0) return;
        cpu_set_t mask;
        CPU_ZERO(&mask); CPU_SET(cpu,&mask);
        OK(sched_getaffinity(0,sizeof(old),&old));
        OK(sched_setaffinity(0,sizeof(mask),&mask));
        changed=true;
    }
    ~Pin(){ if(changed) (void)sched_setaffinity(0,sizeof(old),&old); }
};
struct Tensor {
    void* addr=nullptr;
    aclTensor* ptr=nullptr;
    explicit Tensor(int64_t n) {
        OK(aclrtMalloc(&addr,n*4,ACL_MEM_MALLOC_HUGE_FIRST));
        int64_t dims[]={n,1,1,1}, strides[]={1,1,1,1};
        ptr=aclCreateTensor(dims,4,ACL_FLOAT,strides,0,ACL_FORMAT_ND,dims,4,addr);
        if(!ptr) throw std::runtime_error("aclCreateTensor");
    }
    Tensor(const Tensor&)=delete;
    ~Tensor(){if(ptr)aclDestroyTensor(ptr); if(addr)aclrtFree(addr);}
};
struct Data {
    int n;
    Tensor a,b;
    std::vector<std::unique_ptr<Tensor>> outputs;
    std::vector<float> x,y,got;
    Data(int n_,int width):n(n_),a(n),b(n),x(n),y(n),got(n) {
        std::mt19937 rng(20261216u);
        std::uniform_real_distribution<float> dis(-100,100);
        for(int i=0;i<n;++i){x[i]=dis(rng);y[i]=dis(rng);}
        for(int i=0;i<width;++i)outputs.emplace_back(new Tensor(n));
        OK(aclrtMemcpy(a.addr,n*4,x.data(),n*4,ACL_MEMCPY_HOST_TO_DEVICE));
        OK(aclrtMemcpy(b.addr,n*4,y.data(),n*4,ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void refresh(int seed,int width) {
        // Refresh data at the same address and invalidate previous outputs.
        x[0]=float(seed);
        OK(aclrtMemcpy(a.addr,n*4,x.data(),n*4,ACL_MEMCPY_HOST_TO_DEVICE));
        for(int j=0;j<width;++j)OK(aclrtMemset(outputs[j]->addr,n*4,0xff,n*4));
    }
    void verify(int width) {
        for(int j=0;j<width;++j){
            OK(aclrtMemcpy(got.data(),n*4,outputs[j]->addr,n*4,ACL_MEMCPY_DEVICE_TO_HOST));
            for(int i=0;i<n;++i)if(got[i]!=x[i]+y[i])throw std::runtime_error("CPU mismatch at "+std::to_string(i));
        }
    }
};
struct Stream {
    aclrtStream s=nullptr;
    explicit Stream(unsigned flags){
        if(flags)OK(aclrtCreateStreamWithConfig(&s,0,flags));
        else OK(aclrtCreateStream(&s));
    }
    ~Stream(){if(s)aclrtDestroyStream(s);}
};
struct Obs {long long wall; float event;};
void test(Data& d,string key,int block,int reps,int seq){
    const auto at=key.find('@');
    int cpu=at==string::npos?-1:std::stoi(key.substr(at+1));
    string tag=key.substr(0,at);
    int flags=0;
    auto colon=tag.find(':');
    if(colon!=string::npos){flags=std::stoi(tag.substr(colon+1));tag.resize(colon);}
    if(cpu>1||flags<0||flags>3)throw std::runtime_error("unsupported parameters");
    Pin pin(cpu);
    const bool reference=(tag=="original"), events=(reference||tag=="event"||tag=="eventcache");
    const bool cache=(tag=="cache"||tag=="eventcache"||tag=="batch"||tag=="poll");
    const bool pool=(tag=="pool");
    const int width=tag=="batch"?8:1;
    if(!events&&!cache&&!pool&&tag!="plain")throw std::runtime_error("bad mode");
    const int count=std::max(1,reps/width);
    std::vector<Obs> v(count);
    auto before=ns();
    Stream st(flags);
    aclrtEvent e0=nullptr,e1=nullptr;
    if(events){OK(aclrtCreateEvent(&e0));OK(aclrtCreateEvent(&e1));}
    std::vector<std::unique_ptr<FixedAdd>> jobs;
    if(cache) for(int j=0;j<width;j++)jobs.emplace_back(new FixedAdd(st.s,d.a.ptr,d.b.ptr,d.outputs[j]->ptr));
    std::array<FixedAdd*,8> group{};
    for(size_t j=0;j<jobs.size();j++)group[j]=jobs[j].get();
    auto setup=ns()-before;
    uint64_t capacity=cache?jobs[0]->bytes():0;
    void* scratch=nullptr;
    auto call=[&](){
        float ms=-0.001f;
        uint64_t size=0;
        aclOpExecutor* ex=nullptr;
        void* w=nullptr;
        if(!cache){
            OK(aclnnAddExampleGetWorkspaceSize(d.a.ptr,d.b.ptr,d.outputs[0]->ptr,&size,&ex));
            if(pool){
                if(!scratch && size){OK(aclrtMalloc(&scratch,size,ACL_MEM_MALLOC_HUGE_FIRST));capacity=size;}
                if(size>capacity)throw std::runtime_error("workspace grew");
                w=scratch;
            }else{
                capacity=size;
                if(size)OK(aclrtMalloc(&w,size,ACL_MEM_MALLOC_HUGE_FIRST));
            }
        }
        if(events)OK(aclrtRecordEvent(e0,st.s));
        if(cache){for(auto& job:jobs)job->submit();}
        else OK(aclnnAddExample(w,size,ex,st.s));
        if(events){
            OK(aclrtRecordEvent(e1,st.s));
            if(reference){
                OK(aclrtSynchronizeEvent(e1));
                OK(aclrtEventElapsedTime(&ms,e0,e1));
            }
        }
        if(tag=="poll"){
            // Bounded hint only. Actual completion is always checked by stream synchronization.
            for(int k=0;k<32;++k){
                aclrtStreamStatus status;
                OK(aclrtStreamQuery(st.s,&status));
                if(status==ACL_STREAM_STATUS_COMPLETE) break;
            }
        }
        if(cache) FixedAdd::finishGroup(group.data(),jobs.size());
        else OK(aclrtSynchronizeStream(st.s));
        if(events&&!reference)OK(aclrtEventElapsedTime(&ms,e0,e1));
        if(!cache&&!pool&&w)OK(aclrtFree(w));
        return ms*1000.f;
    };
    d.refresh(-1000-seq,width);
    auto init=ns();call();auto cold=ns()-init;
    d.verify(width);
    for(int k=1;k<3;++k)call();
    // Invalidate all outputs again after warm-up; compare every element after the block.
    d.refresh(1000+seq,width);
    rusage ru0{},ru1{};
    getrusage(RUSAGE_THREAD,&ru0);
    int c0=sched_getcpu();
    auto ct=ns(CLOCK_THREAD_CPUTIME_ID);
    for(int k=0;k<count;++k){
        auto t=ns();float ev=call();auto delta=ns()-t;
        v[k]={delta,ev};
    }
    auto cpu_ns=ns(CLOCK_THREAD_CPUTIME_ID)-ct;
    int c1=sched_getcpu();getrusage(RUSAGE_THREAD,&ru1);
    d.verify(width);
    if(events){OK(aclrtDestroyEvent(e0));OK(aclrtDestroyEvent(e1));}
    if(scratch)OK(aclrtFree(scratch));
    if(capacity!=16777216ULL)throw std::runtime_error("unexpected workspace");
    for(int k=0;k<count;++k){
        printf("DATA,%d,%d,%d,%s,%d,%d,%.3f,%.6f\n",block,seq,d.n,key.c_str(),width,k,v[k].wall/1000.,v[k].event);
    }
    printf("PASS,%d,%d,%d,%s,%d,%d,%llu,%.3f,%.3f,%.3f,%ld,%d,%d\n",block,seq,d.n,key.c_str(),width,count,
        (unsigned long long)capacity,setup/1000.,cold/1000.,cpu_ns/1000.,ru1.ru_nivcsw-ru0.ru_nivcsw,c0,c1);
    fflush(stdout);
}
int main(int argc,char**argv){
    try{
        if(argc!=5){std::cerr<<"usage: host_bench modes rounds repeats seed\n";return 2;}
        std::stringstream list(argv[1]);std::vector<string> keys;string key;
        bool batch=false;
        while(std::getline(list,key,',')){keys.push_back(key);if(key.find("batch")==0)batch=true;}
        int rounds=std::stoi(argv[2]),reps=std::stoi(argv[3]),seed=std::stoi(argv[4]);
        if(rounds<=0||reps<=0||keys.empty())return 2;
        OK(aclInit(nullptr));OK(aclrtSetDevice(0));
        std::vector<int> dims={1024,4096,16384,65536,1048576};
        std::mt19937 g(seed);
        int seq=0;
        for(int r=0;r<rounds;++r){
            std::shuffle(dims.begin(),dims.end(),g);
            for(auto n:dims){
                Data d(n,batch?8:1);
                auto order=keys;
                if((r%2)==1)std::reverse(order.begin(),order.end());
                int off=(r/2+n/1024+seed)%order.size();
                if(r%2)off=(order.size()-off)%order.size();
                std::rotate(order.begin(),order.begin()+off,order.end());
                for(const auto& k:order){std::cerr<<"run "<<r<<" "<<n<<" "<<k<<"\n";test(d,k,r,reps,seq++);}
            }
        }
        OK(aclFinalize());return 0;
    } catch (const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}
}
