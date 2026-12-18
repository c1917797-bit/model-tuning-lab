#pragma once
#include "fast_add.hpp"
namespace add310 {
// Same tensor/lifetime rules as FastAdd. Bounded polling is optional.
// This uses a NORMAL stream, then checks completion with synchronization.
class PollingAdd {
    FastStream stream_{false};
    FixedAdd op_;
public:
    PollingAdd(const aclTensor* a,const aclTensor* b,const aclTensor* out)
        :op_(stream_.get(),a,b,out){}
    void run() {
        op_.submit();
        for(int i=0;i<32;++i) {
            aclrtStreamStatus status;
            check(aclrtStreamQuery(stream_.get(),&status),"aclrtStreamQuery");
            if(status==ACL_STREAM_STATUS_COMPLETE) break;
        }
        op_.finish();
    }
};
} // namespace add310
