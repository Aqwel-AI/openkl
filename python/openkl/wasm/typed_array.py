"""
OpenKL Zero-Copy JavaScript TypedArray Bridge (Phase 228).
Direct view protocol between OpenKL NDArray buffers and JavaScript TypedArrays (Float32Array, Int32Array, etc.).
"""

from typing import Union, List, Tuple, Optional
import openkl._openkl as _C
from openkl.ndarray import NDArray


class TypedArrayView:
    """Zero-copy view descriptor representing a JavaScript TypedArray backed by OpenKL memory."""

    def __init__(self, desc: _C.JSTypedArrayDescriptor, source_array: Optional[NDArray] = None):
        self._desc = desc
        self._source = source_array

    @property
    def type_name(self) -> str:
        return self._desc.type_name

    @property
    def byte_offset(self) -> int:
        return self._desc.byte_offset

    @property
    def length(self) -> int:
        return self._desc.length

    @property
    def byte_length(self) -> int:
        return self._desc.byte_length

    @property
    def bytes_per_element(self) -> int:
        return self._desc.bytes_per_element

    def __len__(self) -> int:
        return self.length

    def generate_js_instantiation(self, buffer_name: str = "wasmMemory.buffer") -> str:
        """Returns the JavaScript expression to instantiate the TypedArray view on the browser."""
        return _C.typed_array_generate_js(self._desc, buffer_name)

    def to_ndarray(self, shape: Optional[Union[List[int], Tuple[int, ...]]] = None) -> NDArray:
        """Reconstructs the OpenKL NDArray wrapping this TypedArray buffer."""
        if shape is None:
            shape = [self.length]
        c_arr = _C.typed_array_from_view(self._desc, list(shape))
        return NDArray(c_arr)

    def __repr__(self) -> str:
        return (f"<TypedArrayView {self.type_name} length={self.length} "
                f"byte_length={self.byte_length} offset={hex(self.byte_offset)}>")


def to_typed_array(arr: NDArray) -> TypedArrayView:
    """Exposes an OpenKL NDArray as a zero-copy JavaScript TypedArray view descriptor."""
    if not isinstance(arr, NDArray):
        from openkl.numpy import asarray
        arr = asarray(arr)
    desc = _C.typed_array_create_view(arr._handle)
    return TypedArrayView(desc, source_array=arr)


def from_typed_array(view: TypedArrayView, shape: Optional[Union[List[int], Tuple[int, ...]]] = None) -> NDArray:
    """Wraps a TypedArrayView into an OpenKL NDArray without memory copying."""
    return view.to_ndarray(shape)


def generate_js_binding(arr_or_view: Union[NDArray, TypedArrayView], buffer_name: str = "wasmMemory.buffer") -> str:
    """Generates the JavaScript expression for constructing the TypedArray over WebAssembly heap memory."""
    if isinstance(arr_or_view, NDArray):
        view = to_typed_array(arr_or_view)
    else:
        view = arr_or_view
    return view.generate_js_instantiation(buffer_name)
