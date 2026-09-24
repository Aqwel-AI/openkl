#include "openkl/openkl.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>

int main() {
    std::cout << "=== OpenKL C++ Core Tests ===" << std::endl;
    std::cout << openkl::Engine::get_device_info() << std::endl;

    // Test 1: Buffer Allocation & Alignment
    {
        auto buf = openkl::Buffer::create(1024, openkl::DeviceType::CPU);
        assert(buf->data() != nullptr);
        assert(reinterpret_cast<uintptr_t>(buf->data()) % 64 == 0); // 64-byte aligned
        std::cout << "[PASS] Test 1: 64-byte aligned Buffer allocation" << std::endl;
    }

    // Test 2: Column from vector and CPU Sum
    {
        std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        auto col = openkl::Column::from_vector(data, openkl::DeviceType::CPU, "numbers");
        assert(col->size() == 5);
        double s = openkl::Engine::sum(*col, openkl::DeviceType::CPU);
        double m = openkl::Engine::mean(*col, openkl::DeviceType::CPU);
        assert(std::fabs(s - 15.0) < 1e-5);
        assert(std::fabs(m - 3.0) < 1e-5);
        std::cout << "[PASS] Test 2: CPU Sum (" << s << ") and Mean (" << m << ")" << std::endl;
    }

    // Test 3: CPU Add & Add Scalar
    {
        std::vector<float> a = {10.0f, 20.0f, 30.0f};
        std::vector<float> b = {1.0f, 2.0f, 3.0f};
        auto col_a = openkl::Column::from_vector(a);
        auto col_b = openkl::Column::from_vector(b);

        auto col_add = openkl::Engine::add(*col_a, *col_b, openkl::DeviceType::CPU);
        assert(std::fabs(col_add->data<float>()[0] - 11.0f) < 1e-5);
        assert(std::fabs(col_add->data<float>()[1] - 22.0f) < 1e-5);
        assert(std::fabs(col_add->data<float>()[2] - 33.0f) < 1e-5);

        auto col_scalar = openkl::Engine::add_scalar(*col_a, 5.0, openkl::DeviceType::CPU);
        assert(std::fabs(col_scalar->data<float>()[0] - 15.0f) < 1e-5);
        std::cout << "[PASS] Test 3: CPU Add and Add Scalar" << std::endl;
    }

    // Test 4: Metal Acceleration (if available)
    if (openkl::Engine::is_metal_available()) {
        std::cout << "Testing Metal GPU compute kernels..." << std::endl;
        const size_t N = 100000;
        std::vector<float> large_data(N, 1.5f);
        auto col_metal = openkl::Column::from_vector(large_data, openkl::DeviceType::Metal, "metal_col");

        double metal_sum = openkl::Engine::sum(*col_metal, openkl::DeviceType::Metal);
        double expected = N * 1.5;
        if (std::fabs(metal_sum - expected) >= 1.0) {
            std::cerr << "Metal sum failed: got " << metal_sum << ", expected " << expected << std::endl;
            return 1;
        }
        std::cout << "[PASS] Test 4: Metal GPU parallel reduction Sum (" << metal_sum << ")" << std::endl;

        // Metal Add
        auto col_add = openkl::Engine::add_scalar(*col_metal, 10.0, openkl::DeviceType::Metal);
        if (std::fabs(col_add->data<float>()[0] - 11.5f) >= 1e-4) {
            std::cerr << "Metal add failed" << std::endl;
            return 1;
        }
        std::cout << "[PASS] Test 5: Metal GPU Add Scalar" << std::endl;
    } else {
        std::cout << "[SKIP] Metal not available on this platform" << std::endl;
    }

    std::cout << "\nAll C++ tests PASSED!" << std::endl;
    return 0;
}
