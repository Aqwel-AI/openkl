"""
OpenKL Edge: Edge AI, Mobile Acceleration & Apple Neural Engine (ANE) Compilation (Phases 286–290).
"""

from .._openkl import (
    # Phase 286
    MILDataType,
    MILTensorType,
    MILOp,
    MILFunction,
    MILProgram,
    ANECodeGenerator,
    # Phase 287
    CoreMLPackageConfig,
    CoreMLWeightMetadata,
    CoreMLExporter,
    # Phase 288
    QuantizationParams,
    EthosOpCode,
    EthosQuantizedOp,
    EthosQuantizedGraph,
    EthosLowerer,
    # Phase 289
    NNAPIDevicePreference,
    NNAPIOperandType,
    NNAPIOperand,
    NNAPIOperation,
    NNAPIModelDescription,
    NNAPICodeGenerator,
    # Phase 290
    EdgeArenaAllocator,
    CompactEdgeOpType,
    CompactTensorDesc,
    CompactEdgeOp,
    CompactEdgeModel,
    EdgeInferenceEngine,
)

__all__ = [
    # Phase 286: Apple Neural Engine (ANE) MIL Generator
    "MILDataType",
    "MILTensorType",
    "MILOp",
    "MILFunction",
    "MILProgram",
    "ANECodeGenerator",

    # Phase 287: CoreML Package (.mlpackage) Zero-Copy Exporter
    "CoreMLPackageConfig",
    "CoreMLWeightMetadata",
    "CoreMLExporter",

    # Phase 288: Arm Ethos & MicroNPU Fixed-Point Tensor Lowerer
    "QuantizationParams",
    "EthosOpCode",
    "EthosQuantizedOp",
    "EthosQuantizedGraph",
    "EthosLowerer",

    # Phase 289: Android NNAPI & Qualcomm Hexagon NPU Code Generator
    "NNAPIDevicePreference",
    "NNAPIOperandType",
    "NNAPIOperand",
    "NNAPIOperation",
    "NNAPIModelDescription",
    "NNAPICodeGenerator",

    # Phase 290: Standalone Minimal C++ Edge Runtime
    "EdgeArenaAllocator",
    "CompactEdgeOpType",
    "CompactTensorDesc",
    "CompactEdgeOp",
    "CompactEdgeModel",
    "EdgeInferenceEngine",
]
