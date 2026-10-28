#include "core/cpu_engine.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>

int main() {
    using namespace openkl;
    volatile double consume = 0;
    std::cout << "operation,elements,threads,median_ms,min_ms,max_ms\n";
    for (size_t n : {size_t{16}, size_t{1048583}}) {
        std::vector<double> values(n);
        for (size_t i = 0; i < n; ++i) values[i] = static_cast<int>(i % 17) - 8;
        auto column = Column::from_vector(values, DeviceType::CPU);
        for (size_t threads : {size_t{1}, size_t{4}}) {
#ifndef OPENKL_BASELINE_BENCH
            cpu::set_reduction_threads(threads);
#else
            if (threads != 1) continue;
#endif
            for (const char* operation : {"sum", "mean", "min", "max", "variance"}) {
                auto run = [&] {
                    if (std::string(operation) == "sum") return cpu::sum(*column);
                    if (std::string(operation) == "mean") return cpu::mean(*column);
                    if (std::string(operation) == "min") return cpu::min(*column);
                    if (std::string(operation) == "max") return cpu::max(*column);
                    return cpu::var(*column, 1);
                };
                consume = run(); // Warmup excludes worker creation and first-touch.
                std::vector<double> samples;
                int repeats = n == 16 ? 10000 : 1;
                for (int sample = 0; sample < 7; ++sample) {
                    auto start = std::chrono::steady_clock::now();
                    for (int i = 0; i < repeats; ++i) consume = run();
                    samples.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count() / repeats);
                }
                std::sort(samples.begin(), samples.end());
                std::cout << operation << ',' << n << ',' << threads << ',' << samples[3]
                          << ',' << samples.front() << ',' << samples.back() << '\n';
            }
        }
    }
    (void)consume;
}
