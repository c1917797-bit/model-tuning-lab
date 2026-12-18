// runner_add_example.cpp — parameterized ACLNN runner for ops-transformer add_example
// usage: runner_add_example <N> [repeats]
//   shape = {N,1,1,1} FP32 (tiling enforces 4-D), device 0
//   NPU event timing around aclnnAddExample second-phase call; exact FP32 golden check vs CPU
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_example.h"

#define CHK(expr, msg)                                                    \
    do {                                                                  \
        auto rc_ = (expr);                                                \
        if (rc_ != ACL_SUCCESS) {                                         \
            fprintf(stderr, "ERROR %s rc=%d\n", (msg), (int)(rc_));       \
            return 1;                                                     \
        }                                                                 \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s N [repeats]\n", argv[0]);
        return 2;
    }
    const int64_t N = atoll(argv[1]);
    const int repeats = (argc > 2) ? atoi(argv[2]) : 20;
    if (N <= 0 || repeats <= 0) return 2;

    CHK(aclInit(nullptr), "aclInit");
    CHK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    CHK(aclrtCreateStream(&stream), "aclrtCreateStream");

    const std::vector<int64_t> shape = {N, 1, 1, 1};
    const int64_t numel = ShapeSize(shape);
    const size_t bytes = static_cast<size_t>(numel) * sizeof(float);

    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
    std::vector<float> hx(numel), hy(numel), hout(numel, 0.0f), expected(numel);
    for (int64_t i = 0; i < numel; ++i) {
        hx[i] = dist(rng);
        hy[i] = dist(rng);
        expected[i] = hx[i] + hy[i];
    }

    void *dx = nullptr, *dy = nullptr, *dout = nullptr;
    CHK(aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHK(aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");
    CHK(aclrtMalloc(&dout, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out");
    CHK(aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "htod x");
    CHK(aclrtMemcpy(dy, bytes, hy.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "htod y");

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    aclTensor* tx = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0,
                                    ACL_FORMAT_ND, shape.data(), shape.size(), dx);
    aclTensor* ty = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0,
                                    ACL_FORMAT_ND, shape.data(), shape.size(), dy);
    aclTensor* to = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0,
                                    ACL_FORMAT_ND, shape.data(), shape.size(), dout);
    if (tx == nullptr || ty == nullptr || to == nullptr) {
        fprintf(stderr, "ERROR aclCreateTensor\n");
        return 1;
    }

    for (int i = 0; i < 3; ++i) {  // warmup: full two-phase invocation each time
        uint64_t ws = 0;
        aclOpExecutor* executor = nullptr;
        CHK(aclnnAddExampleGetWorkspaceSize(tx, ty, to, &ws, &executor), "gw warmup");
        void* w = nullptr;
        if (ws > 0) CHK(aclrtMalloc(&w, ws, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws warmup");
        CHK(aclnnAddExample(w, ws, executor, stream), "run warmup");
        CHK(aclrtSynchronizeStream(stream), "sync warmup");
        if (w) aclrtFree(w);
    }

    aclrtEvent ev0 = nullptr, ev1 = nullptr;
    CHK(aclrtCreateEvent(&ev0), "createEvent0");
    CHK(aclrtCreateEvent(&ev1), "createEvent1");
    double total_ms = 0.0;
    for (int i = 0; i < repeats; ++i) {
        uint64_t ws = 0;
        aclOpExecutor* executor = nullptr;
        CHK(aclnnAddExampleGetWorkspaceSize(tx, ty, to, &ws, &executor), "gw timed");
        void* w = nullptr;
        if (ws > 0) CHK(aclrtMalloc(&w, ws, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws timed");
        CHK(aclrtRecordEvent(ev0, stream), "record0");
        CHK(aclnnAddExample(w, ws, executor, stream), "run timed");
        CHK(aclrtRecordEvent(ev1, stream), "record1");
        CHK(aclrtSynchronizeEvent(ev1), "syncEvent");
        float ms = 0.0f;
        CHK(aclrtEventElapsedTime(&ms, ev0, ev1), "elapsedTime");
        total_ms += ms;
        CHK(aclrtSynchronizeStream(stream), "sync timed");
        if (w) aclrtFree(w);
    }

    CHK(aclrtMemcpy(hout.data(), bytes, dout, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "dtoh out");
    bool passed = true;
    for (int64_t i = 0; i < numel; ++i) {
        if (hout[i] != expected[i]) { passed = false; break; }
    }
    const double mean_us = (total_ms / static_cast<double>(repeats)) * 1000.0;
    printf("{\"N\":%lld,\"passed\":%s,\"mean_us\":%.3f,\"repeats\":%d}\n",
           static_cast<long long>(N), passed ? "true" : "false", mean_us, repeats);

    aclDestroyTensor(tx); aclDestroyTensor(ty); aclDestroyTensor(to);
    aclrtFree(dx); aclrtFree(dy); aclrtFree(dout);
    aclrtDestroyEvent(ev0); aclrtDestroyEvent(ev1);
    aclrtDestroyStream(stream); aclFinalize();
    return passed ? 0 : 1;
}
