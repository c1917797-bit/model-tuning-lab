#pragma once
#include "fixed_add.hpp"
namespace add310 {
// Bind one instance to a single device context, caller, shape and set of addresses.
// For dependent inputs, finish the producer or make its completion visible first.
// run() synchronizes this stream; the output is ready to consume on return.
// Destroy this object before freeing the tensors or finalizing ACL.
class FastStream {
    aclrtStream stream_ = nullptr;
public:
    explicit FastStream(bool fast=true) {
        if(fast) check(aclrtCreateStreamWithConfig(&stream_,0,ACL_STREAM_FAST_SYNC),
                       "aclrtCreateStreamWithConfig(FAST_SYNC)");
        else check(aclrtCreateStream(&stream_),"aclrtCreateStream");
    }
    FastStream(const FastStream&)=delete;
    FastStream& operator=(const FastStream&)=delete;
    aclrtStream get() const noexcept { return stream_; }
    ~FastStream(){ if(stream_) (void)aclrtDestroyStream(stream_); }
};
class FastAdd {
    FastStream stream_;
    FixedAdd op_;
public:
    FastAdd(const aclTensor* a,const aclTensor* b,const aclTensor* out,bool fast=true)
        :stream_(fast),op_(stream_.get(),a,b,out){}
    void run(){ op_.run(); }
    uint64_t workspaceBytes() const noexcept { return op_.bytes(); }
    aclrtStream stream() const noexcept { return stream_.get(); }
};
} // namespace add310
