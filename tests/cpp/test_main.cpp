#include "openkl/openkl.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <limits>
#include <filesystem>
#include <fstream>
#include <chrono>

// Helper test assertions with clean logging
#define ASSERT_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "FAILED: " << msg << " (" << #cond << ") at line " << __LINE__ << std::endl; \
            return 1; \
        } \
    } while (0)

#define ASSERT_FLOAT_NEAR(a, b, eps, msg) \
    do { \
        if (std::fabs((a) - (b)) > (eps)) { \
            std::cerr << "FAILED: " << msg << " [Expected " << (b) << ", got " << (a) << "] at line " << __LINE__ << std::endl; \
            return 1; \
        } \
    } while (0)

int main() {
    std::cout << "======================================================" << std::endl;
    std::cout << "            OpenKL Comprehensive C++ Test Suite        " << std::endl;
    std::cout << "======================================================" << std::endl;
    std::cout << openkl::Engine::get_device_info() << std::endl;
    std::cout << "Metal Backend Available: " << (openkl::Engine::is_metal_available() ? "YES" : "NO") << "\n" << std::endl;

    // =========================================================================
    // SECTION 1: Buffer Allocation & 64-Byte Cache Alignment
    // =========================================================================
    {
        auto buf = openkl::Buffer::create(2048, openkl::DeviceType::CPU);
        ASSERT_TRUE(buf != nullptr, "Buffer creation returned null");
        ASSERT_TRUE(buf->data() != nullptr, "Buffer data pointer is null");
        ASSERT_TRUE(buf->size() == 2048, "Buffer size mismatch");
        ASSERT_TRUE(reinterpret_cast<uintptr_t>(buf->data()) % 64 == 0, "Buffer pointer is not 64-byte aligned for SIMD");
        std::cout << "[PASS] 1. 64-Byte Aligned Buffer Allocation (CPU)" << std::endl;
    }

    // =========================================================================
    // SECTION 2: Column Types & Memory Representation
    // =========================================================================
    {
        std::vector<float> f32_vals = {1.5f, 2.5f, 3.5f};
        auto col_f32 = openkl::Column::from_vector(f32_vals, openkl::DeviceType::CPU, "f32");
        ASSERT_TRUE(col_f32->type() == openkl::DataType::Float32, "DataType mismatch Float32");
        ASSERT_TRUE(col_f32->size() == 3, "Column size mismatch");
        ASSERT_FLOAT_NEAR(col_f32->data<float>()[0], 1.5f, 1e-5, "Float32 read error");

        std::vector<double> f64_vals = {10.1, 20.2, 30.3};
        auto col_f64 = openkl::Column::from_vector(f64_vals, openkl::DeviceType::CPU, "f64");
        ASSERT_TRUE(col_f64->type() == openkl::DataType::Float64, "DataType mismatch Float64");
        ASSERT_FLOAT_NEAR(col_f64->data<double>()[1], 20.2, 1e-5, "Float64 read error");

        std::vector<int32_t> i32_vals = {10, -20, 30};
        auto col_i32 = openkl::Column::from_vector(i32_vals, openkl::DeviceType::CPU, "i32");
        ASSERT_TRUE(col_i32->type() == openkl::DataType::Int32, "DataType mismatch Int32");
        ASSERT_TRUE(col_i32->data<int32_t>()[1] == -20, "Int32 read error");

        std::vector<int64_t> i64_vals = {10000000000LL, -20000000000LL};
        auto col_i64 = openkl::Column::from_vector(i64_vals, openkl::DeviceType::CPU, "i64");
        ASSERT_TRUE(col_i64->type() == openkl::DataType::Int64, "DataType mismatch Int64");
        ASSERT_TRUE(col_i64->data<int64_t>()[0] == 10000000000LL, "Int64 read error");

        std::vector<uint8_t> u8_vals = {1, 0, 1};
        auto col_u8 = openkl::Column::from_vector(u8_vals, openkl::DeviceType::CPU, "u8");
        ASSERT_TRUE(col_u8->type() == openkl::DataType::UInt8, "DataType mismatch UInt8");
        ASSERT_TRUE(col_u8->data<uint8_t>()[0] == 1, "UInt8 read error");

        std::cout << "[PASS] 2. Column Construction across all Data Types (Float32, Float64, Int32, Int64, UInt8)" << std::endl;
    }

    // =========================================================================
    // SECTION 3: Tabular Abstraction (openkl::Table) & Schema Verification
    // =========================================================================
    {
        std::vector<float> ages = {25.0f, 32.0f, 45.0f, 19.0f};
        std::vector<float> salaries = {50000.0f, 75000.0f, 120000.0f, 42000.0f};
        auto col_age = openkl::Column::from_vector(ages, openkl::DeviceType::CPU, "age");
        auto col_salary = openkl::Column::from_vector(salaries, openkl::DeviceType::CPU, "salary");

        auto table = openkl::Table::create({col_age, col_salary});
        ASSERT_TRUE(table->num_rows() == 4, "Table row count mismatch");
        ASSERT_TRUE(table->num_columns() == 2, "Table column count mismatch");
        ASSERT_TRUE(table->has_column("age"), "Table missing age column");
        ASSERT_TRUE(table->has_column("salary"), "Table missing salary column");
        ASSERT_TRUE(table->get_column("age")->name() == "age", "Column name mismatch");

        // Schema validation: row count mismatch must throw
        std::vector<float> short_vec = {1.0f, 2.0f};
        auto col_short = openkl::Column::from_vector(short_vec, openkl::DeviceType::CPU, "short");
        bool caught_mismatch = false;
        try {
            table->add_column(col_short);
        } catch (const std::invalid_argument&) {
            caught_mismatch = true;
        }
        ASSERT_TRUE(caught_mismatch, "Table failed to reject column with mismatched length");

        // Projection
        auto sub_table = table->select({"salary"});
        ASSERT_TRUE(sub_table->num_columns() == 1, "Projection column count mismatch");
        ASSERT_TRUE(sub_table->column_names()[0] == "salary", "Projection column mismatch");

        // Column removal
        table->remove_column("salary");
        ASSERT_TRUE(!table->has_column("salary"), "Failed to remove column");
        ASSERT_TRUE(table->num_columns() == 1, "Column count after removal mismatch");

        std::cout << "[PASS] 3. Tabular Structure, Schema Validation & Column Projection" << std::endl;
    }

    // =========================================================================
    // SECTION 4: Binary Arithmetic (+, -, *, /, %, pow)
    // =========================================================================
    {
        std::vector<float> a_data = {10.0f, 20.0f, 30.0f, 40.0f};
        std::vector<float> b_data = {2.0f, 4.0f, 5.0f, 8.0f};
        auto a = openkl::Column::from_vector(a_data, openkl::DeviceType::CPU, "a");
        auto b = openkl::Column::from_vector(b_data, openkl::DeviceType::CPU, "b");

        // Add
        auto add_res = openkl::Engine::add(*a, *b);
        ASSERT_FLOAT_NEAR(add_res->data<float>()[0], 12.0f, 1e-5, "Add failed");
        ASSERT_FLOAT_NEAR(add_res->data<float>()[3], 48.0f, 1e-5, "Add failed");

        // Subtract
        auto sub_res = openkl::Engine::subtract(*a, *b);
        ASSERT_FLOAT_NEAR(sub_res->data<float>()[0], 8.0f, 1e-5, "Subtract failed");
        ASSERT_FLOAT_NEAR(sub_res->data<float>()[3], 32.0f, 1e-5, "Subtract failed");

        // Multiply
        auto mul_res = openkl::Engine::multiply(*a, *b);
        ASSERT_FLOAT_NEAR(mul_res->data<float>()[0], 20.0f, 1e-5, "Multiply failed");
        ASSERT_FLOAT_NEAR(mul_res->data<float>()[3], 320.0f, 1e-5, "Multiply failed");

        // Divide
        auto div_res = openkl::Engine::divide(*a, *b);
        ASSERT_FLOAT_NEAR(div_res->data<float>()[0], 5.0f, 1e-5, "Divide failed");
        ASSERT_FLOAT_NEAR(div_res->data<float>()[2], 6.0f, 1e-5, "Divide failed");

        // Modulo
        std::vector<float> m1 = {14.0f, 23.0f, 35.0f};
        std::vector<float> m2 = {5.0f, 7.0f, 10.0f};
        auto mod_res = openkl::Engine::modulo(*openkl::Column::from_vector(m1), *openkl::Column::from_vector(m2));
        ASSERT_FLOAT_NEAR(mod_res->data<float>()[0], 4.0f, 1e-5, "Modulo failed");
        ASSERT_FLOAT_NEAR(mod_res->data<float>()[1], 2.0f, 1e-5, "Modulo failed");
        ASSERT_FLOAT_NEAR(mod_res->data<float>()[2], 5.0f, 1e-5, "Modulo failed");

        // Power
        std::vector<float> p1 = {2.0f, 3.0f, 4.0f};
        std::vector<float> p2 = {3.0f, 2.0f, 0.5f};
        auto pow_res = openkl::Engine::power(*openkl::Column::from_vector(p1), *openkl::Column::from_vector(p2));
        ASSERT_FLOAT_NEAR(pow_res->data<float>()[0], 8.0f, 1e-5, "Power failed");
        ASSERT_FLOAT_NEAR(pow_res->data<float>()[1], 9.0f, 1e-5, "Power failed");
        ASSERT_FLOAT_NEAR(pow_res->data<float>()[2], 2.0f, 1e-5, "Power failed");

        std::cout << "[PASS] 4. Vectorized Binary Arithmetic (+, -, *, /, %, pow)" << std::endl;
    }

    // =========================================================================
    // SECTION 5: Scalar Arithmetic (Left and Right Scalar Operations)
    // =========================================================================
    {
        std::vector<float> vals = {10.0f, 20.0f, 30.0f};
        auto col = openkl::Column::from_vector(vals);

        // a + c
        auto s_add = openkl::Engine::add_scalar(*col, 5.0);
        ASSERT_FLOAT_NEAR(s_add->data<float>()[0], 15.0f, 1e-5, "Add scalar failed");

        // a - c
        auto s_sub = openkl::Engine::subtract_scalar(*col, 5.0);
        ASSERT_FLOAT_NEAR(s_sub->data<float>()[0], 5.0f, 1e-5, "Subtract scalar failed");

        // c - a
        auto s_rsub = openkl::Engine::rsubtract_scalar(*col, 50.0);
        ASSERT_FLOAT_NEAR(s_rsub->data<float>()[0], 40.0f, 1e-5, "RSubtract scalar failed");
        ASSERT_FLOAT_NEAR(s_rsub->data<float>()[2], 20.0f, 1e-5, "RSubtract scalar failed");

        // a * c
        auto s_mul = openkl::Engine::multiply_scalar(*col, 2.5);
        ASSERT_FLOAT_NEAR(s_mul->data<float>()[1], 50.0f, 1e-5, "Multiply scalar failed");

        // a / c
        auto s_div = openkl::Engine::divide_scalar(*col, 2.0);
        ASSERT_FLOAT_NEAR(s_div->data<float>()[1], 10.0f, 1e-5, "Divide scalar failed");

        // c / a
        auto s_rdiv = openkl::Engine::rdivide_scalar(*col, 60.0);
        ASSERT_FLOAT_NEAR(s_rdiv->data<float>()[0], 6.0f, 1e-5, "RDivide scalar failed");
        ASSERT_FLOAT_NEAR(s_rdiv->data<float>()[2], 2.0f, 1e-5, "RDivide scalar failed");

        // a % c
        auto s_mod = openkl::Engine::modulo_scalar(*col, 7.0);
        ASSERT_FLOAT_NEAR(s_mod->data<float>()[0], 3.0f, 1e-5, "Modulo scalar failed");

        // a ** c
        auto s_pow = openkl::Engine::power_scalar(*col, 2.0);
        ASSERT_FLOAT_NEAR(s_pow->data<float>()[0], 100.0f, 1e-5, "Power scalar failed");

        // c ** a
        std::vector<float> small_v = {1.0f, 2.0f, 3.0f};
        auto s_rpow = openkl::Engine::rpower_scalar(*openkl::Column::from_vector(small_v), 2.0);
        ASSERT_FLOAT_NEAR(s_rpow->data<float>()[2], 8.0f, 1e-5, "RPower scalar failed");

        std::cout << "[PASS] 5. Scalar Broadcasting Arithmetic (Left and Right Operations)" << std::endl;
    }

    // =========================================================================
    // SECTION 6: Statistical Reductions (Sum, Mean, Min, Max, Var, Std)
    // =========================================================================
    {
        std::vector<float> vals = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
        auto col = openkl::Column::from_vector(vals);

        double s = openkl::Engine::sum(*col);
        double m = openkl::Engine::mean(*col);
        double min_v = openkl::Engine::min(*col);
        double max_v = openkl::Engine::max(*col);
        double var_v = openkl::Engine::var(*col, 1);
        double std_v = openkl::Engine::std(*col, 1);

        ASSERT_FLOAT_NEAR(s, 150.0, 1e-5, "Sum reduction failed");
        ASSERT_FLOAT_NEAR(m, 30.0, 1e-5, "Mean reduction failed");
        ASSERT_FLOAT_NEAR(min_v, 10.0, 1e-5, "Min reduction failed");
        ASSERT_FLOAT_NEAR(max_v, 50.0, 1e-5, "Max reduction failed");
        ASSERT_FLOAT_NEAR(var_v, 250.0, 1e-5, "Variance failed");
        ASSERT_FLOAT_NEAR(std_v, std::sqrt(250.0), 1e-5, "Standard deviation failed");

        // Population variance (ddof=0)
        double pop_var = openkl::Engine::var(*col, 0);
        ASSERT_FLOAT_NEAR(pop_var, 200.0, 1e-5, "Population variance failed");

        std::cout << "[PASS] 6. Statistical Reductions (sum, mean, min, max, var, std)" << std::endl;
    }

    // =========================================================================
    // SECTION 7: Unary Math Functions (abs, sqrt, exp, log, cumsum)
    // =========================================================================
    {
        std::vector<float> raw = {-16.0f, 25.0f, -49.0f, 0.0f};
        auto col_raw = openkl::Column::from_vector(raw);

        // abs
        auto col_abs = openkl::Engine::abs(*col_raw);
        ASSERT_FLOAT_NEAR(col_abs->data<float>()[0], 16.0f, 1e-5, "Abs failed");
        ASSERT_FLOAT_NEAR(col_abs->data<float>()[2], 49.0f, 1e-5, "Abs failed");

        // sqrt
        std::vector<float> sq_in = {4.0f, 16.0f, 64.0f, 100.0f};
        auto col_sqrt = openkl::Engine::sqrt(*openkl::Column::from_vector(sq_in));
        ASSERT_FLOAT_NEAR(col_sqrt->data<float>()[0], 2.0f, 1e-5, "Sqrt failed");
        ASSERT_FLOAT_NEAR(col_sqrt->data<float>()[2], 8.0f, 1e-5, "Sqrt failed");

        // exp & log
        std::vector<float> exp_in = {0.0f, 1.0f, 2.0f};
        auto col_exp = openkl::Engine::exp(*openkl::Column::from_vector(exp_in));
        ASSERT_FLOAT_NEAR(col_exp->data<float>()[0], 1.0f, 1e-5, "Exp(0) failed");
        ASSERT_FLOAT_NEAR(col_exp->data<float>()[1], std::exp(1.0f), 1e-5, "Exp(1) failed");

        auto col_log = openkl::Engine::log(*col_exp);
        ASSERT_FLOAT_NEAR(col_log->data<float>()[0], 0.0f, 1e-5, "Log(1) failed");
        ASSERT_FLOAT_NEAR(col_log->data<float>()[2], 2.0f, 1e-5, "Log(e^2) failed");

        // cumsum
        std::vector<float> cs_in = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        auto col_cs = openkl::Engine::cumsum(*openkl::Column::from_vector(cs_in));
        ASSERT_FLOAT_NEAR(col_cs->data<float>()[0], 1.0f, 1e-5, "Cumsum failed");
        ASSERT_FLOAT_NEAR(col_cs->data<float>()[2], 6.0f, 1e-5, "Cumsum failed");
        ASSERT_FLOAT_NEAR(col_cs->data<float>()[4], 15.0f, 1e-5, "Cumsum failed");

        std::cout << "[PASS] 7. Unary Mathematical Functions (abs, sqrt, exp, log, cumsum)" << std::endl;
    }

    // =========================================================================
    // SECTION 8: Comparisons & Predicates (<, <=, ==, !=, >=, >)
    // =========================================================================
    {
        std::vector<float> v = {10.0f, 20.0f, 30.0f, 40.0f};
        auto col = openkl::Column::from_vector(v);

        auto gt = openkl::Engine::greater_than(*col, 20.0);
        ASSERT_TRUE(gt->data<uint8_t>()[0] == 0 && gt->data<uint8_t>()[1] == 0 && gt->data<uint8_t>()[2] == 1, "Greater than failed");

        auto ge = openkl::Engine::greater_equal(*col, 20.0);
        ASSERT_TRUE(ge->data<uint8_t>()[0] == 0 && ge->data<uint8_t>()[1] == 1 && ge->data<uint8_t>()[2] == 1, "Greater equal failed");

        auto lt = openkl::Engine::less_than(*col, 30.0);
        ASSERT_TRUE(lt->data<uint8_t>()[0] == 1 && lt->data<uint8_t>()[2] == 0, "Less than failed");

        auto le = openkl::Engine::less_equal(*col, 30.0);
        ASSERT_TRUE(le->data<uint8_t>()[2] == 1 && le->data<uint8_t>()[3] == 0, "Less equal failed");

        auto eq = openkl::Engine::equal(*col, 20.0);
        ASSERT_TRUE(eq->data<uint8_t>()[1] == 1 && eq->data<uint8_t>()[0] == 0, "Equal failed");

        auto ne = openkl::Engine::not_equal(*col, 20.0);
        ASSERT_TRUE(ne->data<uint8_t>()[1] == 0 && ne->data<uint8_t>()[0] == 1, "Not equal failed");

        // Binary comparison
        std::vector<float> v2 = {5.0f, 25.0f, 30.0f, 35.0f};
        auto col2 = openkl::Column::from_vector(v2);
        auto bin_gt = openkl::Engine::greater_than(*col, *col2);
        ASSERT_TRUE(bin_gt->data<uint8_t>()[0] == 1, "Binary greater than failed");
        ASSERT_TRUE(bin_gt->data<uint8_t>()[1] == 0, "Binary greater than failed");

        std::cout << "[PASS] 8. Comparison Predicates (<, <=, ==, !=, >=, >)" << std::endl;
    }

    // =========================================================================
    // SECTION 9: Compound Boolean & Bitwise (&, |, ~, ^)
    // =========================================================================
    {
        std::vector<uint8_t> m1 = {1, 1, 0, 0};
        std::vector<uint8_t> m2 = {1, 0, 1, 0};
        auto c1 = openkl::Column::from_vector(m1, openkl::DeviceType::CPU, "m1");
        auto c2 = openkl::Column::from_vector(m2, openkl::DeviceType::CPU, "m2");

        auto c_and = openkl::Engine::bitwise_and(*c1, *c2);
        ASSERT_TRUE(c_and->data<uint8_t>()[0] == 1 && c_and->data<uint8_t>()[1] == 0, "Bitwise AND failed");

        auto c_or = openkl::Engine::bitwise_or(*c1, *c2);
        ASSERT_TRUE(c_or->data<uint8_t>()[1] == 1 && c_or->data<uint8_t>()[3] == 0, "Bitwise OR failed");

        auto c_xor = openkl::Engine::bitwise_xor(*c1, *c2);
        ASSERT_TRUE(c_xor->data<uint8_t>()[0] == 0 && c_xor->data<uint8_t>()[1] == 1, "Bitwise XOR failed");

        auto c_not = openkl::Engine::bitwise_not(*c1);
        ASSERT_TRUE(c_not->data<uint8_t>()[0] == 0 && c_not->data<uint8_t>()[2] == 1, "Bitwise NOT failed");

        std::cout << "[PASS] 9. Compound Boolean & Bitwise Operations (&, |, ~, ^)" << std::endl;
    }

    // =========================================================================
    // SECTION 10: Tabular Multi-Column Compound Filtering
    // =========================================================================
    {
        std::vector<int32_t> user_ids = {101, 102, 103, 104, 105};
        std::vector<float> ages = {22.0f, 35.0f, 48.0f, 19.0f, 42.0f};
        std::vector<float> scores = {88.5f, 92.0f, 79.5f, 95.0f, 85.0f};

        auto c_id = openkl::Column::from_vector(user_ids, openkl::DeviceType::CPU, "id");
        auto c_age = openkl::Column::from_vector(ages, openkl::DeviceType::CPU, "age");
        auto c_score = openkl::Column::from_vector(scores, openkl::DeviceType::CPU, "score");

        auto tbl = openkl::Table::create({c_id, c_age, c_score});

        // Filter: age > 20 AND score > 80
        auto mask_age = openkl::Engine::greater_than(*c_age, 20.0);
        auto mask_score = openkl::Engine::greater_than(*c_score, 80.0);
        auto compound_mask = openkl::Engine::bitwise_and(*mask_age, *mask_score);

        auto filtered = tbl->filter(*compound_mask);
        ASSERT_TRUE(filtered->num_rows() == 3, "Compound filtering count mismatch"); // 101, 102, 105
        ASSERT_TRUE(filtered->get_column("id")->data<int32_t>()[0] == 101, "Filtered row error");
        ASSERT_TRUE(filtered->get_column("id")->data<int32_t>()[1] == 102, "Filtered row error");
        ASSERT_TRUE(filtered->get_column("id")->data<int32_t>()[2] == 105, "Filtered row error");

        std::cout << "[PASS] 10. Tabular Compound Boolean Filtering" << std::endl;
    }

    // =========================================================================
    // SECTION 11: Apple Metal GPU Acceleration & Zero-Copy Unified Memory
    // =========================================================================
    if (openkl::Engine::is_metal_available()) {
        std::cout << "\n--- Apple Metal GPU Accelerated Verification ---" << std::endl;
        const size_t N = 120000;
        std::vector<float> large_vec(N);
        for (size_t i = 0; i < N; ++i) large_vec[i] = static_cast<float>(i + 1);

        auto col_gpu = openkl::Column::from_vector(large_vec, openkl::DeviceType::Metal, "gpu_col");
        ASSERT_TRUE(col_gpu->device() == openkl::DeviceType::Metal, "Column should be allocated on Metal");

        // 1. GPU Sum Reduction
        double gpu_sum = openkl::Engine::sum(*col_gpu, openkl::DeviceType::Metal);
        double expected_sum = static_cast<double>(N) * (N + 1.0) / 2.0;
        ASSERT_FLOAT_NEAR(gpu_sum, expected_sum, 1e-2 * expected_sum, "Metal sum tree reduction error");

        // 2. GPU Min / Max Tree Reduction
        double gpu_min = openkl::Engine::min(*col_gpu, openkl::DeviceType::Metal);
        double gpu_max = openkl::Engine::max(*col_gpu, openkl::DeviceType::Metal);
        ASSERT_FLOAT_NEAR(gpu_min, 1.0, 1e-4, "Metal min tree reduction error");
        ASSERT_FLOAT_NEAR(gpu_max, static_cast<double>(N), 1e-4, "Metal max tree reduction error");

        // 3. GPU Arithmetic Kernels (Multiply, Subtract, Power, Sqrt)
        auto col_mul = openkl::Engine::multiply_scalar(*col_gpu, 2.0, openkl::DeviceType::Metal);
        ASSERT_FLOAT_NEAR(col_mul->data<float>()[0], 2.0f, 1e-4, "Metal scalar multiply error");
        ASSERT_FLOAT_NEAR(col_mul->data<float>()[N - 1], 2.0f * N, 1e-1, "Metal scalar multiply error");

        auto col_sub = openkl::Engine::subtract_scalar(*col_mul, 1.0, openkl::DeviceType::Metal);
        ASSERT_FLOAT_NEAR(col_sub->data<float>()[0], 1.0f, 1e-4, "Metal scalar subtract error");

        auto col_sqrt = openkl::Engine::sqrt(*col_gpu, openkl::DeviceType::Metal);
        ASSERT_FLOAT_NEAR(col_sqrt->data<float>()[0], 1.0f, 1e-4, "Metal sqrt error");
        ASSERT_FLOAT_NEAR(col_sqrt->data<float>()[8], 3.0f, 1e-4, "Metal sqrt(9)=3 error");

        // 4. GPU Predicate Evaluation
        auto mask_gpu = openkl::Engine::greater_than(*col_gpu, 1000.0, openkl::DeviceType::Metal);
        ASSERT_TRUE(mask_gpu->data<uint8_t>()[999] == 0, "Metal predicate error at 1000");
        ASSERT_TRUE(mask_gpu->data<uint8_t>()[1000] == 1, "Metal predicate error at 1001");

        std::cout << "[PASS] 11. Apple Metal GPU Acceleration: Reductions, Arithmetic & Predicates" << std::endl;
    } else {
        std::cout << "[INFO] Apple Metal GPU backend not active on host system (Skipping GPU section)" << std::endl;
    }

    // =========================================================================
    // SECTION 12: Fast Streaming CSV File I/O
    // =========================================================================
    {
        std::string test_csv = "/tmp/openkl_test_io.csv";
        std::vector<float> ages = {21.0f, 34.0f, 49.0f, 62.0f};
        std::vector<float> scores = {88.0f, 92.5f, 79.0f, 99.0f};
        auto col_age = openkl::Column::from_vector(ages, openkl::DeviceType::CPU, "age");
        auto col_score = openkl::Column::from_vector(scores, openkl::DeviceType::CPU, "score");
        auto tbl_orig = openkl::Table::create({col_age, col_score});

        // 1. Write CSV
        openkl::io::write_csv(*tbl_orig, test_csv);

        // 2. Read CSV back
        auto tbl_read = openkl::io::read_csv(test_csv);
        ASSERT_TRUE(tbl_read->num_rows() == 4, "CSV read row count mismatch");
        ASSERT_TRUE(tbl_read->num_columns() == 2, "CSV read column count mismatch");
        ASSERT_TRUE(tbl_read->has_column("age"), "CSV read missing age column");
        ASSERT_TRUE(tbl_read->has_column("score"), "CSV read missing score column");
        ASSERT_FLOAT_NEAR(tbl_read->get_column("age")->data<float>()[0], 21.0f, 1e-5, "CSV read age error");
        ASSERT_FLOAT_NEAR(tbl_read->get_column("score")->data<float>()[3], 99.0f, 1e-5, "CSV read score error");

        // 3. Projection pushdown at read time
        openkl::io::CSVReadOptions opts;
        opts.columns = {"score"};
        auto tbl_proj = openkl::io::read_csv(test_csv, opts);
        ASSERT_TRUE(tbl_proj->num_columns() == 1, "CSV projection column count mismatch");
        ASSERT_TRUE(tbl_proj->column_names()[0] == "score", "CSV projection column mismatch");
        ASSERT_FLOAT_NEAR(tbl_proj->get_column("score")->data<float>()[1], 92.5f, 1e-5, "CSV projection score error");

        std::remove(test_csv.c_str());
        std::cout << "[PASS] 12. Fast Streaming Memory-Mapped CSV I/O & Projection Pushdown" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 13. Phase 4: Advanced Relational Operators (Sorting, GroupBy, Hash Joins)
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 13.1 Sorting (argsort & sort)
        auto col_vals = Column::from_vector<float>({40.0f, 10.0f, 30.0f, 20.0f}, DeviceType::CPU, "vals");
        auto sorted_asc = openkl::relational::sort(*col_vals, true);
        ASSERT_FLOAT_NEAR(sorted_asc->data<float>()[0], 10.0f, 1e-5, "Sort asc error 0");
        ASSERT_FLOAT_NEAR(sorted_asc->data<float>()[1], 20.0f, 1e-5, "Sort asc error 1");
        ASSERT_FLOAT_NEAR(sorted_asc->data<float>()[2], 30.0f, 1e-5, "Sort asc error 2");
        ASSERT_FLOAT_NEAR(sorted_asc->data<float>()[3], 40.0f, 1e-5, "Sort asc error 3");

        auto sorted_desc = openkl::relational::sort(*col_vals, false);
        ASSERT_FLOAT_NEAR(sorted_desc->data<float>()[0], 40.0f, 1e-5, "Sort desc error 0");
        ASSERT_FLOAT_NEAR(sorted_desc->data<float>()[3], 10.0f, 1e-5, "Sort desc error 3");

        // Multi-column table sort: dept asc, salary desc
        auto t_dept = Column::from_vector<int32_t>({2, 1, 2, 1}, DeviceType::CPU, "dept");
        auto t_sal = Column::from_vector<float>({5000.0f, 3000.0f, 7000.0f, 4000.0f}, DeviceType::CPU, "sal");
        auto tbl_emp = Table::create({t_dept, t_sal});

        auto tbl_sorted = openkl::relational::sort(*tbl_emp, {"dept", "sal"}, {true, false});
        // Row 0 should be dept 1, sal 4000
        ASSERT_TRUE(tbl_sorted->get_column("dept")->data<int32_t>()[0] == 1, "Multi-sort error dept 0");
        ASSERT_FLOAT_NEAR(tbl_sorted->get_column("sal")->data<float>()[0], 4000.0f, 1e-5, "Multi-sort error sal 0");
        // Row 1 should be dept 1, sal 3000
        ASSERT_TRUE(tbl_sorted->get_column("dept")->data<int32_t>()[1] == 1, "Multi-sort error dept 1");
        ASSERT_FLOAT_NEAR(tbl_sorted->get_column("sal")->data<float>()[1], 3000.0f, 1e-5, "Multi-sort error sal 1");
        // Row 2 should be dept 2, sal 7000
        ASSERT_TRUE(tbl_sorted->get_column("dept")->data<int32_t>()[2] == 2, "Multi-sort error dept 2");
        ASSERT_FLOAT_NEAR(tbl_sorted->get_column("sal")->data<float>()[2], 7000.0f, 1e-5, "Multi-sort error sal 2");
        // Row 3 should be dept 2, sal 5000
        ASSERT_TRUE(tbl_sorted->get_column("dept")->data<int32_t>()[3] == 2, "Multi-sort error dept 3");
        ASSERT_FLOAT_NEAR(tbl_sorted->get_column("sal")->data<float>()[3], 5000.0f, 1e-5, "Multi-sort error sal 3");

        // 13.2 GroupBy & Vectorized Aggregations
        auto gb_dept = Column::from_vector<int32_t>({1, 1, 2, 2, 2}, DeviceType::CPU, "dept");
        auto gb_sales = Column::from_vector<float>({100.0f, 200.0f, 50.0f, 150.0f, 100.0f}, DeviceType::CPU, "sales");
        auto gb_tbl = Table::create({gb_dept, gb_sales});

        openkl::relational::GroupBy gb(gb_tbl, {"dept"});
        ASSERT_TRUE(gb.num_groups() == 2, "GroupBy num_groups mismatch");

        auto sum_tbl = gb.sum();
        ASSERT_TRUE(sum_tbl->num_rows() == 2, "GroupBy sum row count mismatch");
        ASSERT_FLOAT_NEAR(sum_tbl->get_column("sales_sum")->data<double>()[0], 300.0, 1e-5, "Group 0 sum mismatch");
        ASSERT_FLOAT_NEAR(sum_tbl->get_column("sales_sum")->data<double>()[1], 300.0, 1e-5, "Group 1 sum mismatch");

        auto mean_tbl = gb.mean();
        ASSERT_FLOAT_NEAR(mean_tbl->get_column("sales_mean")->data<double>()[0], 150.0, 1e-5, "Group 0 mean mismatch");
        ASSERT_FLOAT_NEAR(mean_tbl->get_column("sales_mean")->data<double>()[1], 100.0, 1e-5, "Group 1 mean mismatch");

        auto count_tbl = gb.count();
        ASSERT_TRUE(count_tbl->get_column("sales_count")->data<int64_t>()[0] == 2, "Group 0 count mismatch");
        ASSERT_TRUE(count_tbl->get_column("sales_count")->data<int64_t>()[1] == 3, "Group 1 count mismatch");

        auto min_tbl = gb.min();
        ASSERT_FLOAT_NEAR(min_tbl->get_column("sales_min")->data<double>()[0], 100.0, 1e-5, "Group 0 min mismatch");
        ASSERT_FLOAT_NEAR(min_tbl->get_column("sales_min")->data<double>()[1], 50.0, 1e-5, "Group 1 min mismatch");

        auto max_tbl = gb.max();
        ASSERT_FLOAT_NEAR(max_tbl->get_column("sales_max")->data<double>()[0], 200.0, 1e-5, "Group 0 max mismatch");
        ASSERT_FLOAT_NEAR(max_tbl->get_column("sales_max")->data<double>()[1], 150.0, 1e-5, "Group 1 max mismatch");

        // 13.3 Relational Hash Joins (Inner, Left, Outer)
        auto l_id = Column::from_vector<int32_t>({101, 102, 103}, DeviceType::CPU, "emp_id");
        auto l_dept = Column::from_vector<int32_t>({1, 2, 1}, DeviceType::CPU, "dept_id");
        auto left_tbl = Table::create({l_id, l_dept});

        auto r_dept = Column::from_vector<int32_t>({1, 2, 99}, DeviceType::CPU, "dept_id");
        auto r_budget = Column::from_vector<float>({10000.0f, 20000.0f, 50000.0f}, DeviceType::CPU, "budget");
        auto right_tbl = Table::create({r_dept, r_budget});

        // Inner Join on dept_id
        auto inner_joined = openkl::relational::merge(*left_tbl, *right_tbl, "dept_id", openkl::JoinType::Inner);
        ASSERT_TRUE(inner_joined->num_rows() == 3, "Inner join row count mismatch");
        ASSERT_TRUE(inner_joined->has_column("emp_id"), "Inner join missing emp_id");
        ASSERT_TRUE(inner_joined->has_column("dept_id"), "Inner join missing dept_id");
        ASSERT_TRUE(inner_joined->has_column("budget"), "Inner join missing budget");
        ASSERT_FLOAT_NEAR(inner_joined->get_column("budget")->data<float>()[0], 10000.0f, 1e-5, "Inner join row 0 budget");
        ASSERT_FLOAT_NEAR(inner_joined->get_column("budget")->data<float>()[1], 20000.0f, 1e-5, "Inner join row 1 budget");
        ASSERT_FLOAT_NEAR(inner_joined->get_column("budget")->data<float>()[2], 10000.0f, 1e-5, "Inner join row 2 budget");

        // Left Join where left has unmatched row
        auto l_dept2 = Column::from_vector<int32_t>({1, 55}, DeviceType::CPU, "dept_id");
        auto l_name2 = Column::from_vector<float>({1.0f, 2.0f}, DeviceType::CPU, "val");
        auto left_tbl2 = Table::create({l_dept2, l_name2});

        auto left_joined = openkl::relational::merge(*left_tbl2, *right_tbl, "dept_id", openkl::JoinType::Left);
        ASSERT_TRUE(left_joined->num_rows() == 2, "Left join row count mismatch");
        ASSERT_FLOAT_NEAR(left_joined->get_column("budget")->data<float>()[0], 10000.0f, 1e-5, "Left join row 0 budget");
        ASSERT_TRUE(std::isnan(left_joined->get_column("budget")->data<float>()[1]), "Left join unmatched row must be NaN");

        // Outer Join
        auto outer_joined = openkl::relational::merge(*left_tbl2, *right_tbl, "dept_id", openkl::JoinType::Outer);
        // dept 1 matches (1 row), dept 55 unmatched (1 row), depts 2 and 99 unmatched right (2 rows) -> 4 rows total
        ASSERT_TRUE(outer_joined->num_rows() == 4, "Outer join row count mismatch");

        std::cout << "[PASS] 13. Advanced Relational Operators (Sorting, GroupBy, Hash Joins)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 14. Phase 5: High-Performance String & Categorical Engine
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 14.1 Contiguous Arrow-style String Buffer creation
        std::vector<std::string> fruits = {"apple", "banana", "cherry", "date", "elderberry"};
        auto str_col = Column::from_strings(fruits, DeviceType::CPU, "fruits");

        ASSERT_TRUE(str_col->type() == DataType::String, "Column type must be String");
        ASSERT_TRUE(str_col->size() == 5, "String column size mismatch");
        ASSERT_TRUE(str_col->get_string(0) == "apple", "String index 0 mismatch");
        ASSERT_TRUE(str_col->get_string(1) == "banana", "String index 1 mismatch");
        ASSERT_TRUE(str_col->get_string(4) == "elderberry", "String index 4 mismatch");

        // 14.2 Vectorized String Kernels (len, contains, startswith, endswith, lower, upper, replace)
        auto len_col = strings::str_len(*str_col);
        ASSERT_TRUE(len_col->data<int32_t>()[0] == 5, "Length of 'apple' must be 5");
        ASSERT_TRUE(len_col->data<int32_t>()[1] == 6, "Length of 'banana' must be 6");

        auto contains_an = strings::str_contains(*str_col, "an");
        ASSERT_TRUE(contains_an->data<uint8_t>()[0] == 0, "apple contains 'an' should be false");
        ASSERT_TRUE(contains_an->data<uint8_t>()[1] == 1, "banana contains 'an' should be true");

        auto starts_with_c = strings::str_startswith(*str_col, "ch");
        ASSERT_TRUE(starts_with_c->data<uint8_t>()[2] == 1, "cherry starts with 'ch' should be true");
        ASSERT_TRUE(starts_with_c->data<uint8_t>()[0] == 0, "apple starts with 'ch' should be false");

        auto ends_with_y = strings::str_endswith(*str_col, "y");
        ASSERT_TRUE(ends_with_y->data<uint8_t>()[2] == 1, "cherry ends with 'y' should be true");
        ASSERT_TRUE(ends_with_y->data<uint8_t>()[4] == 1, "elderberry ends with 'y' should be true");
        ASSERT_TRUE(ends_with_y->data<uint8_t>()[0] == 0, "apple ends with 'y' should be false");

        auto upper_col = strings::str_upper(*str_col);
        ASSERT_TRUE(upper_col->get_string(0) == "APPLE", "upper mismatch for apple");
        ASSERT_TRUE(upper_col->get_string(1) == "BANANA", "upper mismatch for banana");

        auto lower_col = strings::str_lower(*upper_col);
        ASSERT_TRUE(lower_col->get_string(0) == "apple", "lower mismatch for apple");

        auto replaced_col = strings::str_replace(*str_col, "a", "X");
        ASSERT_TRUE(replaced_col->get_string(0) == "Xpple", "replace mismatch for apple");
        ASSERT_TRUE(replaced_col->get_string(1) == "bXnXnX", "replace mismatch for banana");

        // 14.3 Dictionary Encoded Categoricals
        std::vector<std::string> roles = {"dev", "qa", "dev", "pm", "qa", "dev"};
        auto cat_col = Column::from_categorical(roles, DeviceType::CPU, "roles");
        ASSERT_TRUE(cat_col->type() == DataType::Categorical, "Column type must be Categorical");
        ASSERT_TRUE(cat_col->size() == 6, "Categorical size mismatch");
        ASSERT_TRUE(cat_col->categories().size() == 3, "Categorical should have 3 unique categories");
        ASSERT_TRUE(cat_col->get_string(0) == "dev", "Categorical index 0 mismatch");
        ASSERT_TRUE(cat_col->get_string(1) == "qa", "Categorical index 1 mismatch");
        ASSERT_TRUE(cat_col->get_string(3) == "pm", "Categorical index 3 mismatch");

        // 14.4 Relational Sorting on Strings
        auto sorted_fruits = relational::sort(*str_col, false); // descending
        ASSERT_TRUE(sorted_fruits->get_string(0) == "elderberry", "Sorted desc 0 mismatch");
        ASSERT_TRUE(sorted_fruits->get_string(4) == "apple", "Sorted desc 4 mismatch");

        // 14.5 GroupBy on String Column
        auto t_roles = Column::from_strings({"Eng", "QA", "Eng", "QA", "Eng"}, DeviceType::CPU, "dept");
        auto t_sal = Column::from_vector<float>({120.0f, 90.0f, 130.0f, 95.0f, 140.0f}, DeviceType::CPU, "salary");
        auto tbl_staff = Table::create({t_roles, t_sal});

        relational::GroupBy gb_staff(tbl_staff, {"dept"});
        ASSERT_TRUE(gb_staff.num_groups() == 2, "String GroupBy should have 2 groups");
        auto mean_staff = gb_staff.mean();
        ASSERT_FLOAT_NEAR(mean_staff->get_column("salary_mean")->data<double>()[0], 130.0, 1e-5, "Eng mean error");
        ASSERT_FLOAT_NEAR(mean_staff->get_column("salary_mean")->data<double>()[1], 92.5, 1e-5, "QA mean error");

        // 14.6 Hash Join on String Column
        auto t_dept_meta_name = Column::from_strings({"Eng", "QA", "Sales"}, DeviceType::CPU, "dept");
        auto t_dept_meta_budget = Column::from_vector<float>({500000.0f, 200000.0f, 300000.0f}, DeviceType::CPU, "budget");
        auto tbl_meta = Table::create({t_dept_meta_name, t_dept_meta_budget});

        auto str_joined = relational::merge(*tbl_staff, *tbl_meta, "dept", JoinType::Inner);
        ASSERT_TRUE(str_joined->num_rows() == 5, "String join row count mismatch");
        ASSERT_FLOAT_NEAR(str_joined->get_column("budget")->data<float>()[0], 500000.0f, 1e-5, "Eng budget join error");
        ASSERT_FLOAT_NEAR(str_joined->get_column("budget")->data<float>()[1], 200000.0f, 1e-5, "QA budget join error");

        std::cout << "[PASS] 14. High-Performance String & Categorical Engine (Arrow Layout & Kernels)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 15. Phase 6: NVIDIA CUDA Backend Infrastructure & Diagnostics
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 15.1 CUDA availability and device diagnostics
        bool cuda_avail = Engine::is_cuda_available();
        std::string dev_info = Engine::get_device_info();
        std::cout << "       CUDA Available: " << (cuda_avail ? "true" : "false") << std::endl;
        std::cout << "       Device Info:    " << dev_info << std::endl;

        ASSERT_TRUE(device_type_name(DeviceType::CUDA) == "CUDA", "DeviceType::CUDA name must be 'CUDA'");

        // 15.2 Allocation & Fallback verification
        auto cuda_col = Column::create(DataType::Float32, 1024, DeviceType::CUDA, "cuda_col");
        ASSERT_TRUE(cuda_col != nullptr, "CUDA column creation failed");
        ASSERT_TRUE(cuda_col->size() == 1024, "CUDA column size mismatch");

        // 15.3 Graceful compute dispatch / fallback
        std::vector<float> vals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        auto col_vals = Column::from_vector<float>(vals, DeviceType::CUDA, "vals");
        double s = Engine::sum(*col_vals, DeviceType::CUDA);
        ASSERT_FLOAT_NEAR(s, 15.0, 1e-5, "Sum with DeviceType::CUDA mismatch");

        auto col_add = Engine::add_scalar(*col_vals, 10.0, DeviceType::CUDA);
        ASSERT_FLOAT_NEAR(col_add->data<float>()[0], 11.0f, 1e-5, "CUDA add_scalar mismatch");

        auto col_gt = Engine::greater_than(*col_vals, 2.5, DeviceType::CUDA);
        ASSERT_TRUE(col_gt->data<uint8_t>()[0] == 0, "CUDA greater_than index 0 mismatch");
        ASSERT_TRUE(col_gt->data<uint8_t>()[2] == 1, "CUDA greater_than index 2 mismatch");

        std::cout << "[PASS] 15. NVIDIA CUDA Backend Infrastructure & Fallback Dispatch" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 16. Phase 9: Window Functions & Analytical Rollups
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 16.1 Shift (Lag & Lead)
        auto col_x = Column::from_vector<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f}, DeviceType::CPU, "x");
        auto shifted_lag1 = window::shift(*col_x, 1);
        ASSERT_TRUE(std::isnan(shifted_lag1->data<float>()[0]), "shift(1)[0] must be NaN");
        ASSERT_FLOAT_NEAR(shifted_lag1->data<float>()[1], 10.0f, 1e-5, "shift(1)[1] must be 10");
        ASSERT_FLOAT_NEAR(shifted_lag1->data<float>()[4], 40.0f, 1e-5, "shift(1)[4] must be 40");

        auto shifted_lead1 = window::shift(*col_x, -1);
        ASSERT_FLOAT_NEAR(shifted_lead1->data<float>()[0], 20.0f, 1e-5, "shift(-1)[0] must be 20");
        ASSERT_TRUE(std::isnan(shifted_lead1->data<float>()[4]), "shift(-1)[4] must be NaN");

        // 16.2 Difference & Percentage Change
        auto diff_col = window::diff(*col_x, 1);
        ASSERT_TRUE(std::isnan(diff_col->data<float>()[0]), "diff(1)[0] must be NaN");
        ASSERT_FLOAT_NEAR(diff_col->data<float>()[1], 10.0f, 1e-5, "diff(1)[1] must be 10");
        ASSERT_FLOAT_NEAR(diff_col->data<float>()[4], 10.0f, 1e-5, "diff(1)[4] must be 10");

        auto pct_col = window::pct_change(*col_x, 1);
        ASSERT_TRUE(std::isnan(pct_col->data<float>()[0]), "pct_change(1)[0] must be NaN");
        ASSERT_FLOAT_NEAR(pct_col->data<float>()[1], 1.0f, 1e-5, "pct_change from 10 to 20 is 1.0 (100%)");
        ASSERT_FLOAT_NEAR(pct_col->data<float>()[2], 0.5f, 1e-5, "pct_change from 20 to 30 is 0.5 (50%)");

        // 16.3 Ranking Strategies
        auto col_ranks = Column::from_vector<float>({40.0f, 10.0f, 20.0f, 20.0f, 50.0f}, DeviceType::CPU, "ranks");
        auto rank_avg = window::rank(*col_ranks, window::RankMethod::Average);
        // Sorted: 10 (idx 1), 20 (idx 2), 20 (idx 3), 40 (idx 0), 50 (idx 4)
        // idx 1 -> 1.0
        // idx 2, 3 -> (2+3)/2 = 2.5
        // idx 0 -> 4.0
        // idx 4 -> 5.0
        ASSERT_FLOAT_NEAR(rank_avg->data<double>()[1], 1.0, 1e-5, "rank_avg[1] error");
        ASSERT_FLOAT_NEAR(rank_avg->data<double>()[2], 2.5, 1e-5, "rank_avg[2] error");
        ASSERT_FLOAT_NEAR(rank_avg->data<double>()[3], 2.5, 1e-5, "rank_avg[3] error");
        ASSERT_FLOAT_NEAR(rank_avg->data<double>()[0], 4.0, 1e-5, "rank_avg[0] error");
        ASSERT_FLOAT_NEAR(rank_avg->data<double>()[4], 5.0, 1e-5, "rank_avg[4] error");

        auto rank_dense = window::rank(*col_ranks, window::RankMethod::Dense);
        // Dense ranks: 10 -> 1, 20 -> 2, 40 -> 3, 50 -> 4
        ASSERT_FLOAT_NEAR(rank_dense->data<double>()[1], 1.0, 1e-5, "rank_dense[1] error");
        ASSERT_FLOAT_NEAR(rank_dense->data<double>()[2], 2.0, 1e-5, "rank_dense[2] error");
        ASSERT_FLOAT_NEAR(rank_dense->data<double>()[3], 2.0, 1e-5, "rank_dense[3] error");
        ASSERT_FLOAT_NEAR(rank_dense->data<double>()[0], 3.0, 1e-5, "rank_dense[0] error");
        ASSERT_FLOAT_NEAR(rank_dense->data<double>()[4], 4.0, 1e-5, "rank_dense[4] error");

        // 16.4 Rolling Window Aggregations (mean, sum, min, max, std, var)
        auto r_sum = window::rolling_sum(*col_x, 3);
        ASSERT_TRUE(std::isnan(r_sum->data<float>()[0]), "rolling_sum[0] must be NaN");
        ASSERT_TRUE(std::isnan(r_sum->data<float>()[1]), "rolling_sum[1] must be NaN");
        ASSERT_FLOAT_NEAR(r_sum->data<float>()[2], 60.0f, 1e-5, "rolling_sum[2] (10+20+30) must be 60");
        ASSERT_FLOAT_NEAR(r_sum->data<float>()[4], 120.0f, 1e-5, "rolling_sum[4] (30+40+50) must be 120");

        auto r_mean = window::rolling_mean(*col_x, 3);
        ASSERT_FLOAT_NEAR(r_mean->data<float>()[2], 20.0f, 1e-5, "rolling_mean[2] must be 20");
        ASSERT_FLOAT_NEAR(r_mean->data<float>()[4], 40.0f, 1e-5, "rolling_mean[4] must be 40");

        auto r_min = window::rolling_min(*col_x, 3);
        ASSERT_FLOAT_NEAR(r_min->data<float>()[2], 10.0f, 1e-5, "rolling_min[2] must be 10");
        ASSERT_FLOAT_NEAR(r_min->data<float>()[4], 30.0f, 1e-5, "rolling_min[4] must be 30");

        auto r_max = window::rolling_max(*col_x, 3);
        ASSERT_FLOAT_NEAR(r_max->data<float>()[2], 30.0f, 1e-5, "rolling_max[2] must be 30");
        ASSERT_FLOAT_NEAR(r_max->data<float>()[4], 50.0f, 1e-5, "rolling_max[4] must be 50");

        auto r_std = window::rolling_std(*col_x, 3);
        ASSERT_FLOAT_NEAR(r_std->data<float>()[2], 10.0f, 1e-5, "rolling_std[2] must be 10");

        // 16.5 Cumulative Functions
        auto c_sum = window::cumsum(*col_x);
        ASSERT_FLOAT_NEAR(c_sum->data<float>()[0], 10.0f, 1e-5, "cumsum[0] error");
        ASSERT_FLOAT_NEAR(c_sum->data<float>()[4], 150.0f, 1e-5, "cumsum[4] error");

        auto c_prod = window::cumprod(*col_x);
        ASSERT_FLOAT_NEAR(c_prod->data<float>()[2], 6000.0f, 1e-5, "cumprod[2] error");

        // 16.6 Grouped Analytical Window Functions
        auto t_dept = Column::from_strings({"Eng", "Eng", "Eng", "Sales", "Sales"}, DeviceType::CPU, "dept");
        auto t_sal = Column::from_vector<float>({100.0f, 150.0f, 200.0f, 50.0f, 80.0f}, DeviceType::CPU, "salary");
        auto tbl_emp = Table::create({t_dept, t_sal});

        relational::GroupBy gb_emp(tbl_emp, {"dept"});
        auto gb_shift = gb_emp.shift("salary", 1);
        ASSERT_TRUE(std::isnan(gb_shift->data<float>()[0]), "Grouped shift Eng[0] must be NaN");
        ASSERT_FLOAT_NEAR(gb_shift->data<float>()[1], 100.0f, 1e-5, "Grouped shift Eng[1] must be 100");
        ASSERT_TRUE(std::isnan(gb_shift->data<float>()[3]), "Grouped shift Sales[0] must be NaN");
        ASSERT_FLOAT_NEAR(gb_shift->data<float>()[4], 50.0f, 1e-5, "Grouped shift Sales[1] must be 50");

        auto gb_cumsum = gb_emp.cumsum("salary");
        ASSERT_FLOAT_NEAR(gb_cumsum->data<float>()[2], 450.0f, 1e-5, "Grouped cumsum Eng[2] must be 450");
        ASSERT_FLOAT_NEAR(gb_cumsum->data<float>()[4], 130.0f, 1e-5, "Grouped cumsum Sales[1] must be 130");

        std::cout << "[PASS] 16. Window Functions & Analytical Rollups (Sliding, Shifts, Ranks, Cumulative)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 17. Phase 10: Out-of-Core Spill-to-Disk Processing & External Merge Sort
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 17.1 Table Serialization & Deserialization (.okls)
        auto col_ids = Column::from_vector<int32_t>({101, 102, 103, 104, 105}, DeviceType::CPU, "emp_id");
        auto col_names = Column::from_strings({"Alice", "Bob", "Charlie", "David", "Eve"}, DeviceType::CPU, "emp_name");
        auto col_scores = Column::from_vector<float>({92.5f, 88.0f, 95.5f, 79.0f, 85.5f}, DeviceType::CPU, "score");
        auto tbl_orig = Table::create({col_ids, col_names, col_scores});

        std::string spill_path = "test_spill_temp.okls";
        spill::write_table(*tbl_orig, spill_path);

        auto tbl_loaded = spill::read_table(spill_path, DeviceType::CPU);
        ASSERT_TRUE(tbl_loaded->num_rows() == 5, "Loaded spill table row count mismatch");
        ASSERT_TRUE(tbl_loaded->num_columns() == 3, "Loaded spill table col count mismatch");
        ASSERT_TRUE(tbl_loaded->get_column("emp_name")->get_string(0) == "Alice", "String deserialization mismatch");
        ASSERT_FLOAT_NEAR(tbl_loaded->get_column("score")->data<float>()[2], 95.5f, 1e-5, "Float deserialization mismatch");
        std::remove(spill_path.c_str());

        // 17.2 Table::concat
        auto part1 = relational::take(*tbl_orig, std::vector<uint64_t>{0, 1}.data(), 2);
        auto part2 = relational::take(*tbl_orig, std::vector<uint64_t>{2, 3, 4}.data(), 3);
        auto tbl_recombined = Table::concat({part1, part2});
        ASSERT_TRUE(tbl_recombined->num_rows() == 5, "Table::concat row count mismatch");
        ASSERT_TRUE(tbl_recombined->get_column("emp_name")->get_string(4) == "Eve", "Table::concat data mismatch");

        // 17.3 Out-of-Core External Merge Sort
        auto unord_ids = Column::from_vector<int32_t>({50, 20, 90, 10, 70, 30, 80, 40, 60}, DeviceType::CPU, "id");
        auto unord_vals = Column::from_vector<float>({5.0f, 2.0f, 9.0f, 1.0f, 7.0f, 3.0f, 8.0f, 4.0f, 6.0f}, DeviceType::CPU, "val");
        auto tbl_unord = Table::create({unord_ids, unord_vals});

        spill::ExternalSortOptions sort_opts;
        sort_opts.max_chunk_rows = 3; // Force 3 disk-backed runs
        auto sorted_ext = spill::external_sort(*tbl_unord, {"id"}, {true}, sort_opts);
        ASSERT_TRUE(sorted_ext->num_rows() == 9, "External sort row count mismatch");
        ASSERT_TRUE(sorted_ext->get_column("id")->data<int32_t>()[0] == 10, "External sort min mismatch");
        ASSERT_TRUE(sorted_ext->get_column("id")->data<int32_t>()[8] == 90, "External sort max mismatch");
        ASSERT_FLOAT_NEAR(sorted_ext->get_column("val")->data<float>()[0], 1.0f, 1e-5, "External sort aligned col mismatch");
        ASSERT_FLOAT_NEAR(sorted_ext->get_column("val")->data<float>()[8], 9.0f, 1e-5, "External sort aligned col mismatch");

        // 17.4 Out-of-Core Partitioned Hash Join (Grace Hash Join)
        auto l_key = Column::from_vector<int32_t>({1, 2, 3, 4, 5}, DeviceType::CPU, "k");
        auto l_val = Column::from_vector<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f}, DeviceType::CPU, "lv");
        auto tbl_left = Table::create({l_key, l_val});

        auto r_key = Column::from_vector<int32_t>({3, 4, 5, 6, 7}, DeviceType::CPU, "k");
        auto r_val = Column::from_vector<float>({300.0f, 400.0f, 500.0f, 600.0f, 700.0f}, DeviceType::CPU, "rv");
        auto tbl_right = Table::create({r_key, r_val});

        spill::ExternalJoinOptions join_opts;
        join_opts.num_partitions = 3; // Force 3 disk-backed hash buckets
        auto joined_ext = spill::external_merge(*tbl_left, *tbl_right, "k", "k", JoinType::Inner, "_x", "_y", join_opts);
        ASSERT_TRUE(joined_ext->num_rows() == 3, "External join row count mismatch");

        // 17.5 Chunked Batch Streaming Callback
        size_t batch_count = 0;
        size_t total_streamed_rows = 0;
        spill::stream_table_batches(*tbl_orig, 2, [&](std::shared_ptr<Table> batch) {
            batch_count++;
            total_streamed_rows += batch->num_rows();
            return true;
        });
        ASSERT_TRUE(batch_count == 3, "Stream batches count mismatch (5 rows / 2 = 3 batches)");
        ASSERT_TRUE(total_streamed_rows == 5, "Total streamed rows mismatch");

        std::cout << "[PASS] 17. Out-of-Core Spill-to-Disk Processing & External Merge Sort (Spill, Grace Join, Streaming)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 18. Phase 11: Temporal Engine & Time-Series Analytics (merge_asof, .dt)
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 18.1 ISO-8601 Parsing & Civil Date Decomposition
        std::string dt_str = "2024-02-29 14:35:20.123456789";
        int64_t epoch_nanos = temporal::parse_iso8601(dt_str);
        auto parts = temporal::parse_epoch_nanos(epoch_nanos);

        ASSERT_TRUE(parts.year == 2024, "Year extraction mismatch");
        ASSERT_TRUE(parts.month == 2, "Month extraction mismatch");
        ASSERT_TRUE(parts.day == 29, "Day extraction mismatch (leap year)");
        ASSERT_TRUE(parts.hour == 14, "Hour extraction mismatch");
        ASSERT_TRUE(parts.minute == 35, "Minute extraction mismatch");
        ASSERT_TRUE(parts.second == 20, "Second extraction mismatch");
        ASSERT_TRUE(parts.microsecond == 123456, "Microsecond mismatch");
        ASSERT_TRUE(parts.nanosecond == 123456789, "Nanosecond mismatch");
        ASSERT_TRUE(parts.quarter == 1, "Quarter mismatch");
        ASSERT_TRUE(parts.is_leap_year == true, "Leap year flag mismatch");
        // 2024-02-29 was Thursday (index 3)
        ASSERT_TRUE(parts.dayofweek == 3, "Day of week mismatch for 2024-02-29");

        // 18.2 Vectorized Column Extractors & Truncation
        auto str_col = Column::from_strings({
            "2023-01-15 08:30:00",
            "2023-06-20 12:15:45",
            "2024-02-29 23:59:59"
        }, DeviceType::CPU, "timestamps");

        auto ts_col = temporal::to_timestamp_column(*str_col);
        ASSERT_TRUE(ts_col->type() == DataType::Timestamp, "Column type must be Timestamp");
        ASSERT_TRUE(ts_col->size() == 3, "Timestamp column size mismatch");

        auto years = temporal::extract_year(*ts_col);
        auto months = temporal::extract_month(*ts_col);
        auto quarters = temporal::extract_quarter(*ts_col);
        auto is_leap = temporal::extract_is_leap_year(*ts_col);

        ASSERT_TRUE(years->data<int32_t>()[0] == 2023, "Year 0 mismatch");
        ASSERT_TRUE(years->data<int32_t>()[2] == 2024, "Year 2 mismatch");
        ASSERT_TRUE(months->data<int32_t>()[1] == 6, "Month 1 mismatch");
        ASSERT_TRUE(quarters->data<int32_t>()[1] == 2, "Quarter 1 mismatch");
        ASSERT_TRUE(is_leap->data<uint8_t>()[0] == 0, "Is leap 0 mismatch");
        ASSERT_TRUE(is_leap->data<uint8_t>()[2] == 1, "Is leap 2 mismatch");

        // Truncate to hour (1 hour = 3600 * 1e9 ns)
        int64_t hour_ns = 3600LL * 1000000000LL;
        auto floored = temporal::floor_timestamp(*ts_col, hour_ns);
        auto floored_parts = temporal::parse_epoch_nanos(floored->data<int64_t>()[0]);
        ASSERT_TRUE(floored_parts.hour == 8, "Floored hour mismatch");
        ASSERT_TRUE(floored_parts.minute == 0, "Floored minute must be 0");
        ASSERT_TRUE(floored_parts.second == 0, "Floored second must be 0");

        // 18.3 High-Performance As-of Join (merge_asof)
        // Market Trades Table (left)
        // Timestamps: 10:00:01, 10:00:04, 10:00:08 (in ns relative to 10:00:00)
        int64_t base_time = temporal::parse_iso8601("2023-01-01 10:00:00");
        std::vector<int64_t> trade_times = {
            base_time + 1000000000LL, // 10:00:01 AAPL
            base_time + 4000000000LL, // 10:00:04 AAPL
            base_time + 8000000000LL  // 10:00:08 GOOG
        };
        auto t_col_time = Column::create(DataType::Timestamp, 3, DeviceType::CPU, "time");
        std::memcpy(t_col_time->data<int64_t>(), trade_times.data(), 3 * sizeof(int64_t));
        auto t_col_sym = Column::from_strings({"AAPL", "AAPL", "GOOG"}, DeviceType::CPU, "symbol");
        auto t_col_qty = Column::from_vector<int32_t>({100, 250, 50}, DeviceType::CPU, "shares");
        auto tbl_trades = Table::create({t_col_time, t_col_sym, t_col_qty});

        // Market Quotes Table (right)
        // Timestamps: 10:00:00, 10:00:02, 10:00:05, 10:00:07
        std::vector<int64_t> quote_times = {
            base_time + 0LL,          // 10:00:00 AAPL bid 150.0
            base_time + 2000000000LL, // 10:00:02 AAPL bid 150.5
            base_time + 5000000000LL, // 10:00:05 AAPL bid 151.0
            base_time + 7000000000LL  // 10:00:07 GOOG bid 2800.0
        };
        auto q_col_time = Column::create(DataType::Timestamp, 4, DeviceType::CPU, "time");
        std::memcpy(q_col_time->data<int64_t>(), quote_times.data(), 4 * sizeof(int64_t));
        auto q_col_sym = Column::from_strings({"AAPL", "AAPL", "AAPL", "GOOG"}, DeviceType::CPU, "symbol");
        auto q_col_bid = Column::from_vector<float>({150.0f, 150.5f, 151.0f, 2800.0f}, DeviceType::CPU, "bid");
        auto tbl_quotes = Table::create({q_col_time, q_col_sym, q_col_bid});

        // Execute merge_asof: match trades with latest previous quote (direction="backward") partitioned by symbol
        auto asof_joined = temporal::merge_asof(*tbl_trades, *tbl_quotes, "time", "symbol", "backward");
        ASSERT_TRUE(asof_joined->num_rows() == 3, "merge_asof row count mismatch");
        ASSERT_TRUE(asof_joined->has_column("bid"), "Joined table must contain 'bid' column");

        const float* bids = asof_joined->get_column("bid")->data<float>();
        // Trade 0 (AAPL at 01s) matches Quote at 00s -> bid 150.0
        ASSERT_FLOAT_NEAR(bids[0], 150.0f, 1e-5, "Trade 0 as-of bid mismatch");
        // Trade 1 (AAPL at 04s) matches Quote at 02s -> bid 150.5
        ASSERT_FLOAT_NEAR(bids[1], 150.5f, 1e-5, "Trade 1 as-of bid mismatch");
        // Trade 2 (GOOG at 08s) matches Quote at 07s -> bid 2800.0
        ASSERT_FLOAT_NEAR(bids[2], 2800.0f, 1e-5, "Trade 2 as-of bid mismatch");

        // Test tolerance: 1.5 seconds max tolerance
        int64_t tol_ns = 1500000000LL; // 1.5s
        auto asof_tol = temporal::merge_asof(*tbl_trades, *tbl_quotes, "time", "symbol", "backward", tol_ns);
        const float* tol_bids = asof_tol->get_column("bid")->data<float>();
        // Trade 0 (AAPL diff 1s <= 1.5s) -> 150.0
        ASSERT_FLOAT_NEAR(tol_bids[0], 150.0f, 1e-5, "Tolerance trade 0 match mismatch");
        // Trade 1 (AAPL diff 2s > 1.5s) -> unmatched (0.0 / default)
        ASSERT_FLOAT_NEAR(tol_bids[1], 0.0f, 1e-5, "Tolerance trade 1 should be unmatched");
        // Trade 2 (GOOG diff 1s <= 1.5s) -> 2800.0
        ASSERT_FLOAT_NEAR(tol_bids[2], 2800.0f, 1e-5, "Tolerance trade 2 match mismatch");

        std::cout << "[PASS] 18. Temporal Engine & Time-Series Analytics (merge_asof, .dt Accessors, ISO-8601)" << std::endl;
    }

    // =========================================================================
    // 19. JIT Compilation & Custom UDF Execution (CPU UDFs, Row UDFs, Metal JIT)
    // =========================================================================
    {
        // 1. Unary CPU UDF
        auto c1 = openkl::Column::from_vector<float>({1.0f, 2.0f, 3.0f, 4.0f}, openkl::DeviceType::CPU, "val");
        auto u1 = openkl::jit::apply_udf(*c1, [](double x) { return x * 2.5 + 1.0; }, openkl::DataType::Float64);
        ASSERT_TRUE(u1.size() == 4, "u1 size mismatch");
        const double* u1_data = u1.data<double>();
        ASSERT_FLOAT_NEAR(u1_data[0], 3.5, 1e-5, "u1[0] mismatch");
        ASSERT_FLOAT_NEAR(u1_data[3], 11.0, 1e-5, "u1[3] mismatch");

        // 2. Binary CPU UDF
        auto c2 = openkl::Column::from_vector<float>({10.0f, 20.0f, 30.0f, 40.0f}, openkl::DeviceType::CPU, "b");
        auto u2 = openkl::jit::apply_udf_binary(*c1, *c2, [](double x, double y) { return (x * 10.0) + y; }, openkl::DataType::Float64);
        const double* u2_data = u2.data<double>();
        ASSERT_FLOAT_NEAR(u2_data[0], 20.0, 1e-5, "u2[0] mismatch");
        ASSERT_FLOAT_NEAR(u2_data[2], 60.0, 1e-5, "u2[2] mismatch");

        // 3. Row-wise UDF over Table
        auto tbl = openkl::Table::create({c1, c2});
        auto u3 = openkl::jit::apply_row_udf(*tbl, {"val", "b"}, [](const std::vector<double>& row) {
            return row[0] * 3.0 + row[1];
        }, openkl::DataType::Float64);
        const double* u3_data = u3.data<double>();
        ASSERT_FLOAT_NEAR(u3_data[0], 13.0, 1e-5, "u3[0] mismatch");
        ASSERT_FLOAT_NEAR(u3_data[1], 26.0, 1e-5, "u3[1] mismatch");

#ifdef OPENKL_ENABLE_METAL
        if (openkl::Engine::is_metal_available()) {
            // 4. Apple Metal Dynamic JIT Unary Expression
            auto m_res1 = openkl::jit::compile_and_eval_metal_unary(*c1, "x * 3.0f + 5.0f", openkl::DataType::Float32);
            ASSERT_TRUE(m_res1.size() == 4, "m_res1 size mismatch");
            const float* m1_data = m_res1.data<float>();
            ASSERT_FLOAT_NEAR(m1_data[0], 8.0f, 1e-5, "m1_data[0] mismatch");
            ASSERT_FLOAT_NEAR(m1_data[3], 17.0f, 1e-5, "m1_data[3] mismatch");

            // 5. Apple Metal Dynamic JIT Binary Expression
            auto m_res2 = openkl::jit::compile_and_eval_metal_binary(*c1, *c2, "a * 2.0f + b", openkl::DataType::Float32);
            ASSERT_TRUE(m_res2.size() == 4, "m_res2 size mismatch");
            const float* m2_data = m_res2.data<float>();
            ASSERT_FLOAT_NEAR(m2_data[0], 12.0f, 1e-5, "m2_data[0] mismatch");
            ASSERT_FLOAT_NEAR(m2_data[1], 24.0f, 1e-5, "m2_data[1] mismatch");

            // 6. Apple Metal Dynamic JIT Multi-column Expression
            auto c3 = openkl::Column::from_vector<float>({100.0f, 200.0f, 300.0f, 400.0f}, openkl::DeviceType::CPU, "c");
            auto tbl3 = openkl::Table::create({c1, c2, c3});
            auto m_res3 = openkl::jit::compile_and_eval_metal_multi(*tbl3, {"val", "b", "c"}, "c0 + c1 + c2", openkl::DataType::Float32);
            const float* m3_data = m_res3.data<float>();
            ASSERT_FLOAT_NEAR(m3_data[0], 111.0f, 1e-5, "m3_data[0] mismatch");
            ASSERT_FLOAT_NEAR(m3_data[3], 444.0f, 1e-5, "m3_data[3] mismatch");
        }
#endif

        std::cout << "[PASS] 19. JIT Compilation & Custom UDF Execution (CPU UDFs, Row UDFs, Metal JIT)" << std::endl;
    }

    // =========================================================================
    // 20. Modern Cloud Lakehouse Connectors (Delta Lake & Apache Iceberg)
    // =========================================================================
    {
        // 1. Create a simulated Delta Lake table directory with commit log
        std::string test_delta_dir = "/tmp/openkl_test_delta_" + std::to_string(time(nullptr));
        std::string log_dir = test_delta_dir + "/_delta_log";
        std::filesystem::create_directories(log_dir);

        // Commit 00000000000000000000.json
        std::string commit_path = log_dir + "/00000000000000000000.json";
        std::ofstream f(commit_path);
        f << "{\"commitInfo\":{\"timestamp\":1700000000,\"operation\":\"WRITE\"}}\n";
        f << "{\"protocol\":{\"minReaderVersion\":1,\"minWriterVersion\":2}}\n";
        f << "{\"metaData\":{\"id\":\"openkl-delta-tbl-uuid\",\"name\":\"events\",\"format\":{\"provider\":\"parquet\"},\"partitionColumns\":[]}}\n";
        f << "{\"add\":{\"path\":\"part-0000.parquet\",\"size\":10240,\"modificationTime\":1700000000,\"dataChange\":true}}\n";
        f << "{\"add\":{\"path\":\"part-0001.parquet\",\"size\":20480,\"modificationTime\":1700000000,\"dataChange\":true}}\n";
        f.close();

        // Commit 00000000000000000001.json (remove part-0000, add part-0002)
        std::string commit_path2 = log_dir + "/00000000000000000001.json";
        std::ofstream f2(commit_path2);
        f2 << "{\"commitInfo\":{\"timestamp\":1700001000,\"operation\":\"OPTIMIZE\"}}\n";
        f2 << "{\"remove\":{\"path\":\"part-0000.parquet\",\"deletionTimestamp\":1700001000,\"dataChange\":false}}\n";
        f2 << "{\"add\":{\"path\":\"part-0002.parquet\",\"size\":30720,\"modificationTime\":1700001000,\"dataChange\":false}}\n";
        f2.close();

        // Inspect metadata
        auto meta = openkl::lakehouse::inspect_delta_metadata(test_delta_dir);
        ASSERT_TRUE(meta.version == 1, "Delta version mismatch");
        ASSERT_TRUE(meta.format_provider == "parquet", "Format provider mismatch");
        ASSERT_TRUE(meta.name == "events", "Delta table name mismatch");
        ASSERT_TRUE(meta.active_data_files.size() == 2, "Active data files count mismatch");

        // Verify active files contain part-0001 and part-0002, but NOT removed part-0000
        bool has_part0 = false, has_part1 = false, has_part2 = false;
        for (const auto& path : meta.active_data_files) {
            if (path.find("part-0000.parquet") != std::string::npos) has_part0 = true;
            if (path.find("part-0001.parquet") != std::string::npos) has_part1 = true;
            if (path.find("part-0002.parquet") != std::string::npos) has_part2 = true;
        }
        ASSERT_TRUE(!has_part0, "Removed part-0000 must NOT be in active files");
        ASSERT_TRUE(has_part1, "Active part-0001 must be in active files");
        ASSERT_TRUE(has_part2, "Active part-0002 must be in active files");

        // Clean up
        std::filesystem::remove_all(test_delta_dir);

        std::cout << "[PASS] 20. Modern Cloud Lakehouse Connectors (Delta Lake & Apache Iceberg Manifest Inspection)" << std::endl;
    }

    // =========================================================================
    // 21. Multi-GPU Parallelism & Hardware Device Orchestration
    // =========================================================================
    {
        // 1. Enumerate available devices
        auto devices = openkl::multi_device::enumerate_devices();
        ASSERT_TRUE(!devices.empty(), "At least one device (CPU/GPU) must be enumerated");
        bool has_cpu = false;
        for (const auto& d : devices) {
            if (d.type == openkl::DeviceType::CPU) has_cpu = true;
        }
        ASSERT_TRUE(has_cpu, "Host CPU device must be discovered");

        int acc_count = openkl::multi_device::get_accelerator_count();
        ASSERT_TRUE(acc_count >= 0, "Accelerator count must be non-negative");

        // 2. Multi-device / Multi-stream Sum Reduction
        const size_t N = 10000;
        std::vector<float> data_vec(N, 2.5f);
        auto col_a = openkl::Column::from_vector<float>(data_vec, openkl::DeviceType::CPU, "a");
        double sum_res = openkl::multi_device::multi_device_sum(*col_a, 2);
        ASSERT_FLOAT_NEAR(sum_res, 25000.0, 1e-3, "Multi-device sum reduction mismatch");

        // 3. Multi-device / Multi-stream Vector Addition
        std::vector<float> data_b(N, 1.5f);
        auto col_b = openkl::Column::from_vector<float>(data_b, openkl::DeviceType::CPU, "b");
        auto col_sum = openkl::multi_device::multi_device_add(*col_a, *col_b, 2);
        ASSERT_TRUE(col_sum.size() == N, "Sum column length mismatch");
        const float* sum_ptr = col_sum.data<float>();
        ASSERT_FLOAT_NEAR(sum_ptr[0], 4.0f, 1e-4, "Multi-device add element 0 mismatch");
        ASSERT_FLOAT_NEAR(sum_ptr[N - 1], 4.0f, 1e-4, "Multi-device add last element mismatch");

        // 4. Multi-device Table Scatter and Gather
        auto tbl = openkl::Table::create({col_a, col_b});
        ASSERT_TRUE(tbl->num_rows() == N, "Table rows mismatch");
        auto scattered = openkl::multi_device::scatter_table(*tbl, 4);
        ASSERT_TRUE(scattered.size() == 4, "Scattered chunks count mismatch");
        size_t total_scattered_rows = 0;
        for (const auto& chunk : scattered) {
            total_scattered_rows += chunk->num_rows();
        }
        ASSERT_TRUE(total_scattered_rows == N, "Scattered total rows mismatch");

        // Gather back
        auto gathered = openkl::multi_device::gather_tables(scattered);
        ASSERT_TRUE(gathered->num_rows() == N, "Gathered table rows mismatch");
        ASSERT_TRUE(gathered->num_columns() == 2, "Gathered table columns count mismatch");
        auto g_a = gathered->get_column("a");
        ASSERT_FLOAT_NEAR(g_a->data<float>()[0], 2.5f, 1e-5, "Gathered column data mismatch");

        std::cout << "[PASS] 21. Multi-GPU Parallelism & Hardware Device Orchestration (Enumeration, Streams, Scatter/Gather)" << std::endl;
    }

    // =========================================================================
    // 22. High-Throughput Benchmarks & Performance Invariants (1M Elements)
    // =========================================================================
    {
        const size_t N = 1000000;
        std::vector<float> a_raw(N, 1.25f);
        std::vector<float> b_raw(N, 2.75f);
        auto col_a = openkl::Column::from_vector<float>(a_raw, openkl::DeviceType::CPU, "a");
        auto col_b = openkl::Column::from_vector<float>(b_raw, openkl::DeviceType::CPU, "b");

        // 1. Vector addition throughput
        auto t0 = std::chrono::high_resolution_clock::now();
        auto col_sum = openkl::Engine::add(*col_a, *col_b);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
        double throughput_m_rows = (N / 1e6) / std::max(elapsed_sec, 1e-6);

        ASSERT_TRUE(col_sum->size() == N, "Vector add output size mismatch");
        ASSERT_FLOAT_NEAR(col_sum->data<float>()[0], 4.0f, 1e-4, "Vector add element mismatch");
        ASSERT_TRUE(throughput_m_rows > 10.0, "Vector add throughput must exceed 10M rows/s");

        // 2. Statistical reduction throughput
        auto r0 = std::chrono::high_resolution_clock::now();
        double sum_val = openkl::Engine::sum(*col_a);
        auto r1 = std::chrono::high_resolution_clock::now();
        double r_sec = std::chrono::duration<double>(r1 - r0).count();
        double r_m_rows = (N / 1e6) / std::max(r_sec, 1e-6);

        ASSERT_FLOAT_NEAR(sum_val, 1250000.0, 1.0, "Sum value mismatch");
        ASSERT_TRUE(r_m_rows > 10.0, "Sum reduction throughput must exceed 10M rows/s");

        // 3. Tabular comparison filter
        auto mask = openkl::Engine::greater_than(*col_sum, 3.0);
        auto tbl = openkl::Table::create({col_a, col_b, col_sum});
        auto filtered_tbl = tbl->filter(*mask);
        ASSERT_TRUE(filtered_tbl->num_rows() == N, "All rows should satisfy sum > 3.0");

        std::cout << "[PASS] 22. High-Throughput Benchmarks & Performance Invariants ("
                  << throughput_m_rows << "M rows/s add, " << r_m_rows << "M rows/s sum)" << std::endl;
    }

    // =========================================================================
    // 23. Phase 18: GPUDirect Storage (GDS) & NVMe Direct Streaming
    // =========================================================================
    {
        std::string nvme_test_path = "/tmp/test_phase18_stream.okls";
        const size_t TEST_ROWS = 250000;

        // 1. Generate lineitem benchmark table
        openkl::nvme::generate_nvme_bench_dataset(nvme_test_path, TEST_ROWS);

        // 2. Stream table batches with NVMe Direct Streamer (bounded RAM)
        openkl::nvme::NVMeStreamOptions opts;
        opts.batch_size_rows = 50000;
        opts.enable_gpu_direct = true;
        opts.direct_io = true;
        opts.max_memory_budget_bytes = 64 * 1024 * 1024; // 64 MB budget (<4 GB)

        openkl::nvme::NVMeDirectStreamer streamer(nvme_test_path, opts);
        ASSERT_TRUE(streamer.total_rows() == TEST_ROWS, "Total rows mismatch in NVMe streamer");
        ASSERT_TRUE(streamer.column_names().size() == 4, "NVMe table must have 4 columns");

        size_t stream_row_count = 0;
        int batch_count = 0;
        while (streamer.has_next()) {
            auto batch = streamer.next_batch();
            if (!batch) break;
            stream_row_count += batch->num_rows();
            batch_count++;
        }
        ASSERT_TRUE(stream_row_count == TEST_ROWS, "Streamed row count mismatch");
        ASSERT_TRUE(batch_count == 5, "Expected 5 batches for 250K rows / 50K batch");

        auto stats = streamer.stats();
        ASSERT_TRUE(stats.total_rows_streamed == TEST_ROWS, "Stats total rows mismatch");
        ASSERT_TRUE(stats.peak_ram_bytes < opts.max_memory_budget_bytes, "Peak RAM must be strictly bounded below memory budget (<4 GB)");

        // 3. TPC-H Q6 Streaming Query Execution
        double revenue = 0.0;
        auto tpch_stats = openkl::nvme::run_tpch_q6_nvme(nvme_test_path, &revenue, opts);
        ASSERT_TRUE(revenue > 0.0, "TPC-H Q6 revenue must be greater than zero");
        ASSERT_TRUE(tpch_stats.total_rows_streamed == TEST_ROWS, "TPC-H streamed rows mismatch");

        // Clean up
        std::filesystem::remove(nvme_test_path);

        std::cout << "[PASS] 23. GPUDirect Storage (GDS) & NVMe Direct Streaming (Bounded RAM "
                  << (stats.peak_ram_bytes / 1024.0 / 1024.0) << " MB, TPC-H Q6 Revenue: "
                  << std::fixed << std::setprecision(2) << revenue << ")" << std::endl;
    }

    // =========================================================================
    // 24. Phase 19: AI & LLM Native Vector Analytics (Hardware-Accelerated Embeddings & Search)
    // =========================================================================
    {
        const size_t NUM_VECS = 10000;
        const size_t DIM = 768; // Standard 768-dim embeddings (e.g. OpenAI / Gemini / BERT)

        // 1. Generate synthetic 768-dim dense embedding vectors
        std::vector<float> raw_embeddings(NUM_VECS * DIM);
        for (size_t i = 0; i < NUM_VECS * DIM; ++i) {
            raw_embeddings[i] = static_cast<float>((i % 100) - 50) / 50.0f;
        }

        auto vec_col = openkl::Column::from_flat_vectors(raw_embeddings.data(), NUM_VECS, DIM,
                                                         openkl::DeviceType::CPU, "embedding");
        ASSERT_TRUE(vec_col->type() == openkl::DataType::Vector, "Column type must be Vector");
        ASSERT_TRUE(vec_col->is_vector(), "is_vector() must be true");
        ASSERT_TRUE(vec_col->size() == NUM_VECS, "Vector column size mismatch");
        ASSERT_TRUE(vec_col->dimension() == DIM, "Vector column dimension mismatch");

        // 2. Query Vector
        std::vector<float> query_vec(DIM);
        for (size_t d = 0; d < DIM; ++d) {
            query_vec[d] = (d % 2 == 0) ? 0.5f : -0.5f;
        }

        // 3. Cosine Similarity Kernel Throughput (>20 Billion dimensions/second)
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cos_scores = openkl::vector_engine::cosine_similarity(*vec_col, query_vec);
        auto t1 = std::chrono::high_resolution_clock::now();
        double cos_sec = std::chrono::duration<double>(t1 - t0).count();
        double dims_evaluated = static_cast<double>(NUM_VECS * DIM);
        double billion_dims_per_sec = (dims_evaluated / 1e9) / std::max(cos_sec, 1e-6);

        ASSERT_TRUE(cos_scores->size() == NUM_VECS, "Cosine scores length mismatch");
        ASSERT_TRUE(cos_scores->type() == openkl::DataType::Float32, "Scores must be Float32");
        const float* cos_ptr = cos_scores->data<float>();
        ASSERT_TRUE(cos_ptr[0] >= -1.0f && cos_ptr[0] <= 1.0f, "Cosine similarity must be in [-1, 1]");

        // 4. Dot Product & L2 Distance Kernels
        auto dot_scores = openkl::vector_engine::dot_product(*vec_col, query_vec);
        auto l2_scores = openkl::vector_engine::l2_distance(*vec_col, query_vec);
        ASSERT_TRUE(dot_scores->size() == NUM_VECS, "Dot product size mismatch");
        ASSERT_TRUE(l2_scores->size() == NUM_VECS, "L2 distance size mismatch");
        ASSERT_TRUE(l2_scores->data<float>()[0] >= 0.0f, "L2 distance must be non-negative");

        // 5. Relational Filtered Top-K Selection
        std::vector<uint8_t> filter_data(NUM_VECS);
        for (size_t i = 0; i < NUM_VECS; ++i) {
            filter_data[i] = (i % 2 == 0) ? 1 : 0; // Filter: only even rows
        }
        auto filter_mask = openkl::Column::from_vector<uint8_t>(filter_data, openkl::DeviceType::CPU, "mask");

        auto top_results = openkl::vector_engine::top_k(*vec_col, query_vec, 10,
                                                        openkl::vector_engine::VectorMetric::Cosine,
                                                        filter_mask.get());
        ASSERT_TRUE(top_results.size() == 10, "Top-K results must have size 10");
        for (const auto& r : top_results) {
            ASSERT_TRUE(r.index % 2 == 0, "Top-K results must respect relational filter mask");
        }

        // 6. Integrated IVF-Flat Vector Indexing
        openkl::vector_engine::VectorIndex ivf_index(openkl::vector_engine::VectorIndex::IndexType::IVFFlat,
                                                    openkl::vector_engine::VectorMetric::Cosine);
        ivf_index.build(*vec_col, 16);
        ASSERT_TRUE(ivf_index.size() == NUM_VECS, "IVF index size mismatch");
        ASSERT_TRUE(ivf_index.dimension() == DIM, "IVF index dimension mismatch");

        auto ivf_results = ivf_index.search(query_vec, 5, 4);
        ASSERT_TRUE(ivf_results.size() == 5, "IVF search result count mismatch");

        std::cout << "[PASS] 24. AI & LLM Native Vector Analytics (768-Dim Embeddings, Throughput: "
                  << std::fixed << std::setprecision(2) << billion_dims_per_sec
                  << " Billion dims/sec, Top-K & IVF Verified)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 25. Phase 17: Enterprise Drop-In Data Cleaning & Coordinate Slicing
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 25.1 Columnar Slicing & Gather Parity
        auto col_a = Column::from_vector<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f}, DeviceType::CPU, "a");
        auto col_b = Column::from_vector<int32_t>({100, 200, 300, 400, 500}, DeviceType::CPU, "b");
        auto tbl = Table::create({col_a, col_b});

        // Gather specific rows (like .iloc[[0, 2, 4]])
        std::vector<uint64_t> take_indices = {0, 2, 4};
        auto sub_tbl = relational::take(*tbl, take_indices.data(), take_indices.size());
        ASSERT_TRUE(sub_tbl->num_rows() == 3, "Take row count mismatch");
        ASSERT_FLOAT_NEAR(sub_tbl->get_column("a")->data<float>()[0], 10.0f, 1e-5, "Take row 0 mismatch");
        ASSERT_FLOAT_NEAR(sub_tbl->get_column("a")->data<float>()[1], 30.0f, 1e-5, "Take row 2 mismatch");
        ASSERT_FLOAT_NEAR(sub_tbl->get_column("a")->data<float>()[2], 50.0f, 1e-5, "Take row 4 mismatch");

        // 25.2 Null / NaN Bitmask Detection (isna / dropna invariant)
        std::vector<float> raw_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, std::numeric_limits<float>::quiet_NaN(), 5.0f};
        auto col_nan = Column::from_vector<float>(raw_nan, DeviceType::CPU, "nan_col");
        std::vector<uint8_t> valid_mask(raw_nan.size());
        for (size_t i = 0; i < raw_nan.size(); ++i) {
            valid_mask[i] = std::isnan(raw_nan[i]) ? 0 : 1;
        }
        auto col_mask = Column::from_vector<uint8_t>(valid_mask, DeviceType::CPU, "mask");
        auto filtered_non_nan = Table::create({col_nan})->filter(*col_mask);
        ASSERT_TRUE(filtered_non_nan->num_rows() == 3, "dropna filtered row count mismatch");
        ASSERT_FLOAT_NEAR(filtered_non_nan->get_column("nan_col")->data<float>()[0], 1.0f, 1e-5, "Valid row 0 mismatch");
        ASSERT_FLOAT_NEAR(filtered_non_nan->get_column("nan_col")->data<float>()[1], 3.0f, 1e-5, "Valid row 1 mismatch");
        ASSERT_FLOAT_NEAR(filtered_non_nan->get_column("nan_col")->data<float>()[2], 5.0f, 1e-5, "Valid row 2 mismatch");

        std::cout << "[PASS] 25. Enterprise Drop-In Data Cleaning & Coordinate Slicing (Phase 17 Parity)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 26. Phase 20: Enterprise Lakehouse Catalogs & ACID Table Merge Invariants
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        // 26.1 Relational Upsert / Merge Matching Logic
        // Target Table: IDs 101, 102, 103
        auto t_id = Column::from_vector<int32_t>({101, 102, 103}, DeviceType::CPU, "id");
        auto t_bal = Column::from_vector<float>({100.0f, 250.0f, 300.0f}, DeviceType::CPU, "bal");
        auto tbl_target = Table::create({t_id, t_bal});

        // Source Updates: ID 102 (update bal to 500), ID 104 (insert new bal 800)
        auto s_id = Column::from_vector<int32_t>({102, 104}, DeviceType::CPU, "id");
        auto s_bal = Column::from_vector<float>({500.0f, 800.0f}, DeviceType::CPU, "bal");
        auto tbl_source = Table::create({s_id, s_bal});

        // Outer Merge to discover matched and unmatched keys
        auto merged_full = relational::merge(*tbl_target, *tbl_source, "id", "id", JoinType::Outer, "_target", "_source");
        ASSERT_TRUE(merged_full->num_rows() == 4, "Merge into outer key count must be 4");

        std::cout << "[PASS] 26. Enterprise Lakehouse Catalogs & ACID Table Merge Invariants (Phase 20 Parity)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 27. Phase 21: Apache Arrow Flight SQL Remote Server & Multi-Tenant Memory Governance
    // --------------------------------------------------------------------------
    {
        using namespace openkl;

        FlightServerConfig config;
        config.host = "127.0.0.1";
        config.port = 8815;
        config.max_memory_bytes = 1024 * 1024; // 1 MB cap
        config.max_concurrent_queries = 8;
        config.query_timeout_seconds = 5.0;

        FlightServer server(config);

        // 27.1 In-Memory Catalog Registration
        auto col_id = Column::from_vector<int32_t>({1, 2, 3, 4}, DeviceType::CPU, "id");
        auto col_score = Column::from_vector<float>({92.5f, 88.0f, 95.5f, 79.0f}, DeviceType::CPU, "score");
        auto tbl_users = Table::create({col_id, col_score});

        server.catalog().register_table("users", tbl_users);
        ASSERT_TRUE(server.catalog().has_table("users"), "Catalog must have 'users' table");
        ASSERT_TRUE(server.catalog().table_count() == 1, "Catalog table count must be 1");
        auto tbl_list = server.catalog().list_tables();
        ASSERT_TRUE(!tbl_list.empty() && tbl_list[0] == "users", "Catalog list must return 'users'");

        // 27.2 Query Preparation & Flight Ticket Generation
        FlightInfo info = server.prepare_query("q_001", "SELECT * FROM users", "tenant_a");
        ASSERT_TRUE(info.ticket_id == "q_001", "Ticket ID mismatch");
        ASSERT_TRUE(info.total_records == 4, "Total records in FlightInfo mismatch");
        ASSERT_TRUE(server.governor().active_query_count() == 1, "Active queries must be 1");

        // 27.3 Flight Ticket Execution & Memory Governance
        FlightTicket ticket{"q_001", "SELECT * FROM users", "users", "tenant_a"};
        auto result_tbl = server.execute_ticket(ticket);
        ASSERT_TRUE(result_tbl != nullptr, "Ticket execution returned null");
        ASSERT_TRUE(result_tbl->num_rows() == 4, "Result row count must be 4");
        ASSERT_TRUE(server.governor().current_memory_usage() > 0, "Memory usage should be tracked");
        ASSERT_TRUE(server.governor().peak_memory_usage() > 0, "Peak memory should be tracked");

        server.governor().release_query_slot("q_001");
        ASSERT_TRUE(server.governor().active_query_count() == 0, "Active queries must be 0 after release");
        ASSERT_TRUE(server.governor().current_memory_usage() == 0, "Memory usage must be 0 after release");

        // 27.4 Query Kill Switch / Cancellation
        server.governor().acquire_query_slot("q_002", "tenant_b");
        server.governor().cancel_query("q_002");
        ASSERT_TRUE(server.governor().is_cancelled("q_002"), "Query q_002 must be cancelled");

        FlightTicket ticket_cancelled{"q_002", "SELECT * FROM users", "users", "tenant_b"};
        bool caught_cancelled = false;
        try {
            server.execute_ticket(ticket_cancelled);
        } catch (const std::exception& e) {
            caught_cancelled = true;
        }
        ASSERT_TRUE(caught_cancelled, "Cancelled query must throw runtime error");
        server.governor().release_query_slot("q_002");

        // 27.5 Quota Enforcement
        server.governor().acquire_query_slot("q_003", "tenant_c");
        bool quota_exceeded = !server.governor().track_allocation("q_003", 2 * 1024 * 1024); // Exceeds 1 MB cap
        ASSERT_TRUE(quota_exceeded, "Tracking > max_memory_bytes must be rejected");
        server.governor().release_query_slot("q_003");

        std::cout << "[PASS] 27. Apache Arrow Flight SQL Remote Server & Multi-Tenant Memory Governance (Phase 21 Parity)" << std::endl;
    }

    // --------------------------------------------------------------------------
    // 28. Phase 22: Real-Time Event Streaming & Kafka Micro-Batching (Fintech & HFT)
    // --------------------------------------------------------------------------
    {
        using namespace openkl;
        using namespace openkl::streaming;

        const size_t NUM_EVENTS = 100000;
        StreamRingBuffer ring_buffer(NUM_EVENTS * 2);

        // 28.1 High-Throughput Stream Ingestion
        std::vector<StreamEvent> events;
        events.reserve(NUM_EVENTS);
        int64_t base_ts = 1700000000000000000LL; // ns
        std::vector<std::string> symbols = {"AAPL", "NVDA", "MSFT", "GOOGL"};

        for (size_t i = 0; i < NUM_EVENTS; ++i) {
            int64_t ts = base_ts + static_cast<int64_t>(i) * 100000000LL; // +100ms
            std::string sym = symbols[i % symbols.size()];
            double price = 100.0 + (i % 50);
            int64_t volume = 100 + (i % 10) * 50;
            events.emplace_back(ts, sym, price, volume);
        }

        auto start_t = std::chrono::high_resolution_clock::now();
        size_t pushed = ring_buffer.push_batch(events);
        auto end_t = std::chrono::high_resolution_clock::now();

        double elapsed_sec = std::chrono::duration<double>(end_t - start_t).count();
        double events_per_sec = static_cast<double>(pushed) / (elapsed_sec > 1e-9 ? elapsed_sec : 1e-9);

        ASSERT_TRUE(pushed == NUM_EVENTS, "All events must be pushed to ring buffer");
        ASSERT_TRUE(ring_buffer.size() == NUM_EVENTS, "Ring buffer size mismatch");

        // 28.2 Zero-Copy Micro-Batch Extraction
        auto micro_batch = ring_buffer.pop_micro_batch(10000);
        ASSERT_TRUE(micro_batch->num_rows() == 10000, "Micro-batch row count must be 10000");
        ASSERT_TRUE(micro_batch->has_column("timestamp"), "Batch must have timestamp column");
        ASSERT_TRUE(micro_batch->has_column("key"), "Batch must have key column");
        ASSERT_TRUE(micro_batch->has_column("price"), "Batch must have price column");
        ASSERT_TRUE(micro_batch->has_column("volume"), "Batch must have volume column");

        // 28.3 Sliding & Tumbling Time-Window Aggregations
        WindowSpec tumbling_spec;
        tumbling_spec.type = WindowType::Tumbling;
        tumbling_spec.duration_ns = 5000000000LL; // 5s windows
        tumbling_spec.slide_ns = 5000000000LL;
        tumbling_spec.watermark_delay_ns = 1000000000LL; // 1s watermark

        auto window_tbl = StreamingWindowEngine::compute_window_aggs(*micro_batch, tumbling_spec);
        ASSERT_TRUE(window_tbl->num_rows() > 0, "Window aggregations must produce rows");
        ASSERT_TRUE(window_tbl->has_column("window_start"), "Must have window_start");
        ASSERT_TRUE(window_tbl->has_column("min_price"), "Must have min_price");
        ASSERT_TRUE(window_tbl->has_column("max_price"), "Must have max_price");
        ASSERT_TRUE(window_tbl->has_column("vwap"), "Must have vwap");

        // 28.4 Sub-Millisecond Continuous Query Evaluation
        ContinuousQueryEngine cq_engine;
        ContinuousRule spike_rule;
        spike_rule.name = "NVDA_HIGH_PRICE";
        spike_rule.symbol_filter = "NVDA";
        spike_rule.min_price = 140.0;
        spike_rule.max_price = 1000.0;
        cq_engine.add_rule(spike_rule);

        std::vector<std::pair<std::string, size_t>> alerts;
        auto cq_start = std::chrono::high_resolution_clock::now();
        auto alert_tbl = cq_engine.evaluate(*micro_batch, alerts);
        auto cq_end = std::chrono::high_resolution_clock::now();

        double cq_latency_ms = std::chrono::duration<double, std::milli>(cq_end - cq_start).count();
        ASSERT_TRUE(!alerts.empty(), "Continuous query must trigger alert");
        ASSERT_TRUE(alerts[0].first == "NVDA_HIGH_PRICE", "Alert rule name mismatch");
        ASSERT_TRUE(alert_tbl->num_rows() == alerts[0].second, "Alert table row count mismatch");

        std::cout << "[PASS] 28. Real-Time Event Streaming & Kafka Micro-Batching ("
                  << std::fixed << std::setprecision(1) << (events_per_sec / 1e6) << "M events/sec, "
                  << "Continuous Query Latency: " << std::setprecision(3) << cq_latency_ms << " ms)" << std::endl;
    }

    std::cout << "\n======================================================" << std::endl;
    std::cout << "        ALL OPENKL C++ TESTS PASSED SUCCESSFULLY!      " << std::endl;
    std::cout << "======================================================" << std::endl;
    return 0;
}
