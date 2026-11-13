"""
OpenKL Edge: Edge AI, Mobile Acceleration & Apple Neural Engine (ANE) Compilation .
"""

from.._openkl import (
    MILDataType,
    MILTensorType,
    MILOp,
    MILFunction,
    MILProgram,
    ANECodeGenerator,
    CoreMLPackageConfig,
    CoreMLWeightMetadata,
    CoreMLExporter,
    QuantizationParams,
    EthosOpCode,
    EthosQuantizedOp,
    EthosQuantizedGraph,
    EthosLowerer,
    NNAPIDevicePreference,
    NNAPIOperandType,
    NNAPIOperand,
    NNAPIOperation,
    NNAPIModelDescription,
    NNAPICodeGenerator,
    EdgeArenaAllocator,
    CompactEdgeOpType,
    CompactTensorDesc,
    CompactEdgeOp,
    CompactEdgeModel,
    EdgeInferenceEngine,
)

__all__ = [
    # Apple Neural Engine (ANE) MIL Generator
    "MILDataType",
    "MILTensorType",
    "MILOp",
    "MILFunction",
    "MILProgram",
    "ANECodeGenerator",

    # CoreML Package (.mlpackage) Zero-Copy Exporter
    "CoreMLPackageConfig",
    "CoreMLWeightMetadata",
    "CoreMLExporter",

    # Arm Ethos & MicroNPU Fixed-Point Tensor Lowerer
    "QuantizationParams",
    "EthosOpCode",
    "EthosQuantizedOp",
    "EthosQuantizedGraph",
    "EthosLowerer",

    # Android NNAPI & Qualcomm Hexagon NPU Code Generator
    "NNAPIDevicePreference",
    "NNAPIOperandType",
    "NNAPIOperand",
    "NNAPIOperation",
    "NNAPIModelDescription",
    "NNAPICodeGenerator",

    # Standalone Minimal C++ Edge Runtime
    "EdgeArenaAllocator",
    "CompactEdgeOpType",
    "CompactTensorDesc",
    "CompactEdgeOp",
    "CompactEdgeModel",
    "EdgeInferenceEngine",
]
