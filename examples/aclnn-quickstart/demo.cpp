// CPU wiring check only. No CANN headers, NPU, device estimates or tuning claims.
#include "trial.hpp"
#include <algorithm>
#include <functional>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    const bool inject = argc == 2 && std::string(argv[1]) == "--break-oracle";
    try {
        for (int n : {1023, 4096}) {
            std::vector<int> input(n), output(n);
            op_trial::compare(std::cout, "neg_" + std::to_string(n),
                [&](int r, int i) {
                    for (int j = 0; j < n; ++j) input[j] = j + 1000 * r + i;
                    std::fill(output.begin(), output.end(), 1234567);
                },
                [&](bool candidate) {
                    if (candidate)
                        std::transform(input.begin(), input.end(), output.begin(), std::negate<int>());
                    else
                        for (int j = 0; j < n; ++j) output[j] = -input[j];
                    if (candidate && inject) ++output.back();
                },
                [&](int, int) {
                    for (int j = 0; j < n; ++j)
                        if (output[j] != -input[j]) throw std::runtime_error("incorrect negation");
                });
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
