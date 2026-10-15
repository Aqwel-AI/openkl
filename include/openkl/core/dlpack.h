#ifndef OPENKL_DLPACK_H_
#define OPENKL_DLPACK_H_

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*!
 * \brief The device type in DLPack
 */
typedef enum {
  /*! \brief CPU device */
  kDLCPU = 1,
  /*! \brief CUDA GPU device */
  kDLCUDA = 2,
  /*! \brief Pinned CUDA CPU memory by cudaMallocHost */
  kDLCUDAHost = 3,
  /*! \brief OpenCL devices */
  kDLOpenCL = 4,
  /*! \brief Vulkan buffer for next generation graphics and compute */
  kDLVulkan = 5,
  /*! \brief Metal for Apple GPU */
  kDLMetal = 6,
  /*! \brief Verilog simulator device */
  kDLVPI = 7,
  /*! \brief ROCm GPUs for AMD GPUs */
  kDLROCm = 8,
  /*! \brief Pinned ROCm CPU memory */
  kDLROCmHost = 9,
  /*! \brief Reserved extension device */
  kDLExtDev = 10,
  /*! \brief CUDA managed/unified memory allocated by cudaMallocManaged */
  kDLCUDAManaged = 11,
  /*! \brief Unified shared memory (USM) allocated by sycl::malloc_shared */
  kDLOneAPI = 12,
  /*! \brief GPU support for WebAssembly / WebGPU */
  kDLWebGPU = 13,
  /*! \brief Qualcomm Hexagon DSP */
  kDLHexagon = 14,
  /*! \brief Microsoft Azure Maia AI Accelerator */
  kDLMAIA = 15,
} DLDeviceType;

/*!
 * \brief A Device structure for DLPack
 */
typedef struct {
  DLDeviceType device_type;
  int32_t device_id;
} DLDevice;

/*!
 * \brief The type code in DLDataType
 */
typedef enum {
  kDLInt = 0,
  kDLUInt = 1,
  kDLFloat = 2,
  kDLOpaqueHandle = 3,
  kDLBfloat = 4,
  kDLComplex = 5,
  kDLBool = 6,
} DLDataTypeCode;

/*!
 * \brief The data type the tensor can hold
 */
typedef struct {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} DLDataType;

/*!
 * \brief Plain C Tensor object, does not manage memory
 */
typedef struct {
  void* data;
  DLDevice device;
  int32_t ndim;
  DLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} DLTensor;

/*!
 * \brief C Tensor object, manage memory of DLTensor
 */
typedef struct DLManagedTensor {
  DLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

#ifdef __cplusplus
}
#endif

#endif  // OPENKL_DLPACK_H_
