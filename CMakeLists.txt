cmake_minimum_required(VERSION 3.20)
project(openkl VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimization and compiler options
option(OPENKL_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(OPENKL_ENABLE_ASAN)
    if(NOT MSVC)
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
        add_link_options(-fsanitize=address,undefined)
        message(STATUS "[OpenKL] AddressSanitizer & UndefinedBehaviorSanitizer enabled")
    endif()
endif()

if(MSVC)
    add_compile_options(/O2 /W4 /utf-8 /EHsc /bigobj /DNOMINMAX /DWIN32_LEAN_AND_MEAN)
else()
    if(NOT OPENKL_ENABLE_ASAN)
        add_compile_options(-O3 -Wall -Wextra)
    else()
        add_compile_options(-O1 -Wall -Wextra)
    endif()
endif()

# ==============================================================================
# Platform & Accelerator Detection
# ==============================================================================
option(OPENKL_ENABLE_METAL "Enable Apple Metal GPU acceleration" OFF)
option(OPENKL_ENABLE_CUDA  "Enable NVIDIA CUDA GPU acceleration" OFF)

if(APPLE)
    enable_language(OBJCXX)
    set(OPENKL_ENABLE_METAL ON)
    message(STATUS "[OpenKL] Apple Silicon / macOS detected. Enabling Metal acceleration.")
endif()

# Check for NVIDIA CUDA compiler
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(OPENKL_ENABLE_CUDA ON)
    message(STATUS "[OpenKL] NVIDIA CUDA compiler detected: ${CMAKE_CUDA_COMPILER}. Enabling CUDA acceleration.")
else()
    message(STATUS "[OpenKL] NVIDIA CUDA compiler (nvcc) not detected. CUDA acceleration disabled on this host.")
endif()

# ==============================================================================
# Core Library Sources
# ==============================================================================
set(OPENKL_CORE_SOURCES
    src/core/buffer.cpp
    src/core/column.cpp
    src/core/cpu_engine.cpp
    src/core/csv_io.cpp
    src/core/engine.cpp
    src/core/relational.cpp
    src/core/string_engine.cpp
    src/core/table.cpp
    src/core/window.cpp
    src/core/spill.cpp
    src/core/temporal.cpp
    src/core/jit.cpp
    src/core/lakehouse.cpp
    src/core/multi_gpu.cpp
    src/core/nvme_stream.cpp
    src/core/vector_engine.cpp
    src/core/flight_server.cpp
    src/core/stream_engine.cpp
    src/core/geo_engine.cpp
    src/core/ml_engine.cpp
    src/core/graph_engine.cpp
    src/core/federated_engine.cpp
    src/core/ipc_engine.cpp
    src/core/wasm_engine.cpp
    src/core/shuffle_engine.cpp
    src/core/adaptive_opt.cpp
    src/core/crypto_engine.cpp
    src/core/timeseries_engine.cpp
    src/core/media_engine.cpp
    src/core/nlq_engine.cpp
    src/core/ivm_engine.cpp
    src/core/dl_loader.cpp
    src/core/cloud_storage.cpp
    src/core/codegen.cpp
    src/core/web_engine.cpp
    src/core/consensus.cpp
    src/core/h3_engine.cpp
    src/core/codec.cpp
    src/core/tuner.cpp
    src/core/rag_engine.cpp
    src/core/adbc_engine.cpp
    src/core/reshape.cpp
    src/core/nested.cpp
    src/core/expr.cpp
    src/core/resample.cpp
    src/core/scan.cpp
    src/core/categorical.cpp
    src/core/join.cpp
    src/core/interop.cpp
    src/core/nulls.cpp
    src/core/groupby_spill.cpp
    src/core/multiindex.cpp
    src/core/c_data.cpp
    src/core/decimal.cpp
    src/core/ndarray.cpp
    src/core/linalg.cpp
    src/core/random.cpp
    src/core/fft.cpp
    src/core/plot.cpp
    src/core/dlpack.cpp
    src/core/mesh.cpp
    src/core/io_hdf5.cpp
    src/core/zstd_array.cpp
    src/core/cloud_tensor.cpp
    src/core/mmap_array.cpp
    src/core/arrow_tensor.cpp
    src/core/parquet_tensor.cpp
    src/core/shm_tensor.cpp
    src/core/sparse_matrix.cpp
    src/core/sparse_spmm.cpp
    src/core/sparse_solvers.cpp
    src/core/sparse_graph.cpp
    src/core/attention_flash.cpp
    src/core/rope.cpp
    src/core/paged_cache.cpp
    src/core/transformer_ops.cpp
    src/core/vector_distance.cpp
    src/core/vector_pq.cpp
    src/core/vector_hnsw.cpp
    src/core/vector_hybrid_rag.cpp
    src/core/vector_index.cpp
    src/core/jit_ir.cpp
    src/core/jit_fusion.cpp
    src/core/jit_memory_planner.cpp
    src/core/jit_compiler.cpp
    src/wasm/simd128.cpp
    src/wasm/wgsl.cpp
    src/wasm/typed_array.cpp
    src/wasm/wasm_c_api.cpp
    src/core/multimodal_audio.cpp
    src/core/multimodal_vision.cpp
    src/core/multimodal_dataloader.cpp
    src/core/mamba_prefix_scan.cpp
    src/core/mamba_discretization.cpp
    src/core/mamba_selective_scan.cpp
    src/core/mamba_causal_conv1d.cpp
    src/core/mamba_block.cpp
    src/core/diffusion_flow_matching.cpp
    src/core/diffusion_schedules.cpp
    src/core/diffusion_attention.cpp
    src/core/diffusion_patchify.cpp
    src/core/diffusion_pipeline.cpp
    src/core/quant_awq.cpp
    src/core/quant_gptq.cpp
    src/core/quant_smoothquant.cpp
    src/core/quant_gemv.cpp
    src/core/quant_loader.cpp
    src/core/rlhf_log_prob.cpp
    src/core/rlhf_dpo.cpp
    src/core/rlhf_gae.cpp
    src/core/rlhf_ppo.cpp
    src/core/rlhf_trainer.cpp
    src/core/opt_sketches.cpp
    src/core/opt_join_order.cpp
    src/core/opt_aqe.cpp
    src/core/opt_self_tuning.cpp
    src/core/opt_multi_query.cpp
    src/core/edge_mil_gen.cpp
    src/core/edge_coreml_export.cpp
    src/core/edge_ethos_lowerer.cpp
    src/core/edge_nnapi_gen.cpp
    src/core/edge_runtime.cpp
    src/core/device_dispatcher.cpp
    src/core/device_coexec.cpp
    src/core/device_context.cpp
    src/core/device_profiler.cpp
    src/core/device_stream.cpp
    src/core/tabular_tensor_bridge.cpp
    src/sql/tensor_virtual_table.cpp
    src/sql/tensor_sql_scanner.cpp
    src/column/vector_column.cpp
    src/kernels/vector_distance.cpp
    src/autograd/relational_nodes.cpp
    src/memory/virtual_page_table.cpp
    src/memory/tier_manager.cpp
    src/engine/heterogeneous_splitter.cpp
    src/ipc/shm_ring_buffer.cpp
    src/io/direct_nvme_io.cpp
    src/kernels/bitnet_gemm.cpp
    src/llm/paged_radix_kv_cache.cpp
    src/io/fast_model_loader.cpp
    src/text/fast_tokenizer.cpp
    src/media/hardware_media_decoder.cpp
    src/pack/packager.cpp
    src/serve/micro_server.cpp
    src/snapshot/cow_checkpoint.cpp
    src/polyhedral/symbolic_fusion.cpp
    src/reproducibility/bit_exact_engine.cpp
    src/debug/hardware_trap.cpp
    src/viz/terminal_visualizer.cpp
)

set(OPENKL_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/openkl
)

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
endif()

if(OPENKL_ENABLE_METAL)
    list(APPEND OPENKL_CORE_SOURCES src/metal/metal_engine.mm)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders QUIET)
endif()

if(OPENKL_ENABLE_CUDA)
    list(APPEND OPENKL_CORE_SOURCES src/cuda/cuda_engine.cu src/cuda/cuda_gds.cpp)
endif()

add_library(openkl_core STATIC ${OPENKL_CORE_SOURCES})
target_include_directories(openkl_core PUBLIC ${OPENKL_INCLUDE_DIRS})

find_package(ZLIB REQUIRED)
target_link_libraries(openkl_core PUBLIC ZLIB::ZLIB)

if(APPLE)
    target_link_libraries(openkl_core PUBLIC ${ACCELERATE_FRAMEWORK})
endif()

if(OPENKL_ENABLE_METAL)
    target_compile_definitions(openkl_core PUBLIC OPENKL_ENABLE_METAL)
    target_link_libraries(openkl_core PUBLIC ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
    if(MPS_FRAMEWORK)
        target_link_libraries(openkl_core PUBLIC ${MPS_FRAMEWORK})
        target_compile_definitions(openkl_core PUBLIC OPENKL_ENABLE_MPS)
    endif()
    # Enable ARC for Objective-C++ files
    set_source_files_properties(src/metal/metal_engine.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

if(OPENKL_ENABLE_CUDA)
    target_compile_definitions(openkl_core PUBLIC OPENKL_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(openkl_core PUBLIC CUDA::cudart)
    set_target_properties(openkl_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()

# ==============================================================================
# Python Bindings (pybind11)
# ==============================================================================
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Attempt to locate pybind11 via CMake config or Python module
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(pybind11_DIR)
        find_package(pybind11 CONFIG REQUIRED PATHS "${pybind11_DIR}")
    else()
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG        v2.13.6
        )
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()

message(STATUS "[OpenKL] Using pybind11 version: ${pybind11_VERSION}")

# Build Python C++ extension module
pybind11_add_module(_openkl python/bindings.cpp)
target_link_libraries(_openkl PRIVATE openkl_core)
target_include_directories(_openkl PRIVATE ${OPENKL_INCLUDE_DIRS})

# Place the shared library directly inside python/openkl for in-tree imports
set_target_properties(_openkl PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/python/openkl"
)

# ==============================================================================
# Testing Targets
# ==============================================================================
enable_testing()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_main.cpp")
    add_executable(openkl_cpp_tests tests/cpp/test_main.cpp)
    target_link_libraries(openkl_cpp_tests PRIVATE openkl_core)
    add_test(NAME CppTests COMMAND openkl_cpp_tests)
endif()

# Phase 316: openkl-pack CLI executable
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/openkl_pack.cpp")
    add_executable(openkl-pack src/tools/openkl_pack.cpp)
    target_link_libraries(openkl-pack PRIVATE openkl_core)
endif()
