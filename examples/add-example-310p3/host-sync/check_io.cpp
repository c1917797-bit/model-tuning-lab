#include "fast_add.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <time.h>
using namespace add310;
#define OK(call) check((call),#call)
static long long ns() {
    timespec t{};
    if(clock_gettime(CLOCK_MONOTONIC_RAW,&t)) throw std::runtime_error("clock");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
struct Buffer {
    void* ptr=nullptr;
    aclTensor* tensor=nullptr;
    explicit Buffer(int64_t n) {
        OK(aclrtMalloc(&ptr,4*n,ACL_MEM_MALLOC_HUGE_FIRST));
        int64_t d[]={n,1,1,1}, s[]={1,1,1,1};
        tensor=aclCreateTensor(d,4,ACL_FLOAT,s,0,ACL_FORMAT_ND,d,4,ptr);
        if(!tensor)throw std::runtime_error("tensor allocation");
    }
    Buffer(const Buffer&)=delete;
    ~Buffer(){if(tensor)aclDestroyTensor(tensor);if(ptr)aclrtFree(ptr);}
};
static void ordinary(Buffer& a,Buffer& b,Buffer& out,aclrtStream stream){
    uint64_t bytes=0;
    void* workspace=nullptr;
    aclOpExecutor* exec=nullptr;
    OK(aclnnAddExampleGetWorkspaceSize(a.tensor,b.tensor,out.tensor,&bytes,&exec));
    if(bytes)OK(aclrtMalloc(&workspace,bytes,ACL_MEM_MALLOC_HUGE_FIRST));
    OK(aclnnAddExample(workspace,bytes,exec,stream));
    OK(aclrtSynchronizeStream(stream));
    if(workspace)OK(aclrtFree(workspace));
}
static void run(int n,int round,int key,int count){
    const bool reuse=key>=2,fast=key%2;
    const char* names[]={"plain","plain:2","cache","cache:2"};
    const size_t bytes=4ULL*n;
    std::vector<float> x(n),y(n),z(n);
    std::mt19937 rng(20261216u+round);
    std::uniform_real_distribution<float> dis(-100,100);
    for(int j=0;j<n;j++){x[j]=dis(rng);y[j]=dis(rng);}
    Buffer a(n),b(n),out(n);
    std::unique_ptr<FastAdd> fixed;
    std::unique_ptr<FastStream> normal;
    if(reuse)fixed=std::make_unique<FastAdd>(a.tensor,b.tensor,out.tensor,fast);
    else normal=std::make_unique<FastStream>(fast);
    auto stream=reuse?fixed->stream():normal->get();
    std::vector<std::array<double,3>> times(count);
    for(int it=-3;it<count;it++){
        // Two independent updates make stale results visible. Host input generation and checks are excluded.
        x[0]=float(it*2+1);y[n-1]=float(1000-it);
        long long start=ns();
        OK(aclrtMemcpy(a.ptr,bytes,x.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        OK(aclrtMemcpy(b.ptr,bytes,y.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        long long sent=ns();
        if(reuse)fixed->run();else ordinary(a,b,out,stream);
        long long done=ns();
        OK(aclrtMemcpy(z.data(),bytes,out.ptr,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
        long long end=ns();
        if(it>=0)times[it]={(sent-start)/1e3,(done-sent)/1e3,(end-done)/1e3};
        for(int j=0;j<n;j++)if(z[j]!=x[j]+y[j])throw std::runtime_error("stale/wrong output");
    }
    for(int it=0;it<count;it++)std::printf("IO,%d,%d,%s,%d,%.3f,%.3f,%.3f\n",
       round,n,names[key],it,times[it][0],times[it][1],times[it][2]);
    std::printf("PASS,%d,%d,%s,%d\n",round,n,names[key],count);
    std::fflush(stdout);
}
int main(){
    try{
        OK(aclInit(nullptr));OK(aclrtSetDevice(0));
        std::vector<int> dims={1024,4096,16384,65536,1048576};
        std::mt19937 g(1915);
        for(int r=0;r<8;r++){
            std::shuffle(dims.begin(),dims.end(),g);
            for(int n:dims)for(int j=0;j<4;j++)run(n,r,(r/2+(r%2?3-j:j))%4,64);
        }
        OK(aclFinalize());return 0;
    } catch (const std::exception& e){std::fprintf(stderr,"ERROR %s\n",e.what());return 1;}
}
