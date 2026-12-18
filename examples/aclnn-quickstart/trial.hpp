#pragma once
// C++17. Call from an initialized runner with two synchronous implementations.
// A prepares the same inputs as B. The oracle must throw on a mismatch.
#include <chrono>
#include <iomanip>
#include <locale>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace op_trial {
template<class Prepare, class Run, class Verify>
void compare(std::ostream& out, const std::string& id, Prepare prepare,
             Run run_and_wait, Verify verify, int rounds = 4,
             int samples = 100, int warmup = 3) {
    if (id.empty() || id.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos ||
        rounds < 2 || rounds % 2 || samples < 2 || warmup < 1)
        throw std::invalid_argument("invalid case id or trial size");
    using clock = std::chrono::steady_clock;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(6);
    std::vector<double> us(samples);
    for (int r = 0; r < rounds; ++r) {
        for (int slot = 0; slot < 2; ++slot) {
            const bool candidate = (r % 2) != slot;  // AB, BA
            for (int i = -warmup; i < samples; ++i) {
                prepare(r, i); // deterministic, including negative warmup indices
                const auto start = clock::now();
                run_and_wait(candidate);
                const auto end = clock::now();
                verify(r, i);  // include warmups, outside measured interval
                if (i >= 0)
                    us[i] = std::chrono::duration<double, std::micro>(end - start).count();
            }
            // Emit the block only after every output passed.
            for (int i = 0; i < samples; ++i)
                out << id << ',' << r << ',' << (candidate ? 'B' : 'A')
                    << ',' << i << ',' << us[i] << '\n';
            if (!out) throw std::runtime_error("cannot write samples");
        }
    }
}
} // namespace op_trial
