#pragma once
#include <acl/acl.h>
#include <aclnnop/aclnn_add_example.h>
#include <stdexcept>
#include <string>

namespace add310 {
inline void check(int code, const char* api) {
    if (code != 0) throw std::runtime_error(std::string(api)+" failed rc="+std::to_string(code));
}

// A single caller and a fixed set of tensors, addresses, context and stream.
// Keep the stream, tensors and their backing allocations alive until after this object.
// Inputs may be refreshed in place between completed calls. No concurrent reuse.
class FixedAdd {
    aclrtStream stream_;
    aclOpExecutor* exec_ = nullptr;
    void* workspace_ = nullptr;
    uint64_t bytes_ = 0;
    bool pending_ = false;
public:
    FixedAdd(aclrtStream stream, const aclTensor* x, const aclTensor* y, const aclTensor* out)
        : stream_(stream) {
        check(aclnnAddExampleGetWorkspaceSize(x,y,out,&bytes_,&exec_), "GetWorkspaceSize");
        check(aclSetAclOpExecutorRepeatable(exec_), "aclSetAclOpExecutorRepeatable");
        if (bytes_) {
            int rc = aclrtMalloc(&workspace_,bytes_,ACL_MEM_MALLOC_HUGE_FIRST);
            if (rc) {
                aclDestroyAclOpExecutor(exec_);
                check(rc,"aclrtMalloc");
            }
        }
    }
    FixedAdd(const FixedAdd&) = delete;
    FixedAdd& operator=(const FixedAdd&) = delete;
    uint64_t bytes() const noexcept { return bytes_; }
    void submit() {
        if (pending_) throw std::logic_error("finish the previous call first");
        check(aclnnAddExample(workspace_,bytes_,exec_,stream_),"aclnnAddExample");
        pending_ = true;
    }
    void finish() {
        if (pending_) {
            check(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
            pending_ = false;
        }
    }
    static void finishGroup(FixedAdd* const* group, size_t count) {
        if (!count) return;
        for (size_t j=0;j<count;++j) {
            if (!group[j] || !group[j]->pending_ || group[j]->stream_!=group[0]->stream_)
                throw std::logic_error("all jobs must be pending on the same stream");
        }
        check(aclrtSynchronizeStream(group[0]->stream_), "aclrtSynchronizeStream");
        for (size_t j=0;j<count;++j) group[j]->pending_=false;
    }
    void run() { submit(); finish(); }
    ~FixedAdd() {
        if (pending_) (void)aclrtSynchronizeStream(stream_);
        if (exec_) (void)aclDestroyAclOpExecutor(exec_);
        if (workspace_) (void)aclrtFree(workspace_);
    }
};
} // namespace add310
