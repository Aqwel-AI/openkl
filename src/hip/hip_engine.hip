// Both backends compile the same kernels and ownership logic against their
// respective native runtimes; public symbols live in openkl::hip here.
#define OPENKL_GPU_HIP 1
#include "../cuda/cuda_engine.cu"
