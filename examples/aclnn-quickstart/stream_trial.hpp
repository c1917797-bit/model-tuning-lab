#pragma once
#include "trial.hpp"
#include <acl/acl.h>

// Only for an ACL runtime that supports ACL_STREAM_FAST_SYNC.
// Supply the existing operator runner, including its checked stream sync.
namespace op_trial {
class Stream {
    aclrtStream stream_ = nullptr;
public:
    explicit Stream(bool fast) {
        const auto rc = fast
            ? aclrtCreateStreamWithConfig(&stream_, 0, ACL_STREAM_FAST_SYNC)
            : aclrtCreateStream(&stream_);
        if (rc != 0)
            throw std::runtime_error(std::string(fast ? "fast" : "ordinary") +
                                     " stream creation failed: " + std::to_string(rc));
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { if (stream_) (void)aclrtDestroyStream(stream_); }
    aclrtStream get() const { return stream_; }
};

template<class Prepare, class Run, class Verify>
void compare_streams(std::ostream& out, const std::string& id, Prepare prepare,
                     Run run_and_wait, Verify verify, int rounds = 4,
                     int samples = 100, int warmup = 3) {
    Stream normal(false), fast(true);
    compare(out, id, prepare, [&](bool b) {
        run_and_wait(b ? fast.get() : normal.get());
    }, verify, rounds, samples, warmup);
}
} // namespace op_trial
