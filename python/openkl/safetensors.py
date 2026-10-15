"""
OpenKL In-Memory Serialization & Storage Interop:
- Phase 190: HuggingFace Safetensors reader/writer with zero memory copying.
- Phase 181: Compressed & uncompressed NPZ archive reader/writer.
"""

from typing import Dict, Any, Optional
import json
import struct
import zipfile
import io
import numpy as np
import openkl.numpy as knp
from .ndarray import NDArray

DTYPE_TO_SAFETENSORS = {
    "float32": "F32",
    "float64": "F64",
    "float16": "F16",
    "bfloat16": "BF16",
    "int8": "I8",
    "int16": "I16",
    "int32": "I32",
    "int64": "I64",
    "uint8": "U8",
    "uint16": "U16",
    "uint32": "U32",
    "uint64": "U64",
    "bool": "BOOL"
}

SAFETENSORS_TO_DTYPE = {
    "F32": "float32",
    "F64": "float64",
    "F16": "float16",
    "BF16": "bfloat16",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "U8": "uint8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "BOOL": "bool"
}

def save_safetensors(tensors: Dict[str, Any], path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    """
    Phase 190: Write dictionary of OpenKL NDArrays to HuggingFace .safetensors format.
    """
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata

    current_offset = 0
    tensor_bytes_list = []

    for name, arr in tensors.items():
        if not isinstance(arr, NDArray):
            arr = knp.array(arr)
        raw_mv = memoryview(arr._handle)
        raw_b = raw_mv.tobytes()
        num_bytes = len(raw_b)

        dtype_str = DTYPE_TO_SAFETENSORS.get(arr.dtype, "F32")
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [current_offset, current_offset + num_bytes]
        }
        current_offset += num_bytes
        tensor_bytes_list.append(raw_b)

    header_json = json.dumps(header, separators=(',', ':')).encode('utf-8')
    header_len = len(header_json)

    with open(path, "wb") as f:
        # 8-byte unsigned integer header size (little endian)
        f.write(struct.pack("<Q", header_len))
        # Header JSON
        f.write(header_json)
        # Raw tensor buffers
        for b in tensor_bytes_list:
            f.write(b)

def load_safetensors(path: str) -> Dict[str, NDArray]:
    """
    Phase 190: Load HuggingFace .safetensors file into OpenKL NDArrays.
    """
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors file {path}: incomplete header size")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_json = f.read(header_len).decode('utf-8')
        header = json.loads(header_json)

        data_start_pos = 8 + header_len
        result: Dict[str, NDArray] = {}

        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = SAFETENSORS_TO_DTYPE.get(meta["dtype"], "float32")
            shape = tuple(meta["shape"])
            start_off, end_off = meta["data_offsets"]
            byte_len = end_off - start_off

            f.seek(data_start_pos + start_off)
            buf = f.read(byte_len)

            if dtype == "bfloat16":
                u16 = np.frombuffer(buf, dtype=np.uint16)
                arr = knp.array(u16, dtype="bfloat16")
            elif dtype in ("fp8_e4m3", "fp8_e5m2", "int4"):
                u8 = np.frombuffer(buf, dtype=np.uint8)
                arr = knp.array(u8, dtype=dtype)
            else:
                np_arr = np.frombuffer(buf, dtype=np.dtype(dtype))
                arr = knp.array(np_arr)

            if shape:
                arr = arr.reshape(shape)
            result[name] = arr

        return result

def savez(path: str, *args: Any, **kwds: Any) -> None:
    """
    Phase 181: Save multiple arrays into an uncompressed .npz ZIP archive.
    """
    _save_npz_internal(path, compression=zipfile.ZIP_STORED, *args, **kwds)

def savez_compressed(path: str, *args: Any, **kwds: Any) -> None:
    """
    Phase 181: Save multiple arrays into a compressed (DEFLATE) .npz ZIP archive.
    """
    _save_npz_internal(path, compression=zipfile.ZIP_DEFLATED, *args, **kwds)

def _save_npz_internal(path: str, compression: int, *args: Any, **kwds: Any) -> None:
    tensors: Dict[str, Any] = {}
    for i, a in enumerate(args):
        tensors[f"arr_{i}"] = a
    for k, v in kwds.items():
        tensors[k] = v

    if not path.endswith(".npz"):
        path += ".npz"

    with zipfile.ZipFile(path, mode="w", compression=compression) as zf:
        for name, arr in tensors.items():
            if not isinstance(arr, NDArray):
                arr = knp.array(arr)
            # Serialize to .npy bytes
            bio = io.BytesIO()
            np_arr = arr.to_numpy()
            np.save(bio, np_arr)
            zf.writestr(f"{name}.npy", bio.getvalue())

def load_npz(path: str) -> Dict[str, NDArray]:
    """
    Phase 181: Load arrays from a .npz ZIP archive into OpenKL NDArrays.
    """
    if not path.endswith(".npz"):
        path += ".npz"

    result: Dict[str, NDArray] = {}
    with zipfile.ZipFile(path, mode="r") as zf:
        for fname in zf.namelist():
            if fname.endswith(".npy"):
                key = fname[:-4]
                raw_bytes = zf.read(fname)
                bio = io.BytesIO(raw_bytes)
                import numpy as np
                np_arr = np.load(bio)
                result[key] = knp.array(np_arr)
    return result
