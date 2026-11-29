import numpy as np
from typing import Union, Tuple, Optional, List, Any
from openkl._openkl import (
    CSRMatrix as _CSRMatrix,
    CSCMatrix as _CSCMatrix,
    COOMatrix as _COOMatrix,
    BSRMatrix as _BSRMatrix,
    sparse_spmv as _sparse_spmv,
    sparse_spmm as _sparse_spmm,
    sparse_spmm_dense_sparse as _sparse_spmm_dense_sparse,
    sparse_bsr_spmm as _sparse_bsr_spmm,
    sparse_spgemm as _sparse_spgemm,
    sparse_add as _sparse_add,
    DataType
)
from openkl.ndarray import NDArray


def _as_ndarray(val: Any, dtype: Optional[str] = None) -> NDArray:
    if isinstance(val, NDArray):
        return val
    from openkl.numpy import array as _array
    return _array(val, dtype=dtype)


class csr_matrix:
    """Compressed Sparse Row (CSR) matrix."""
    __array_priority__ = 1000.0
    __array_ufunc__ = None

    def __init__(self, arg, shape: Optional[Tuple[int, int]] = None, dtype: Optional[str] = None):
        if isinstance(arg, _CSRMatrix):
            self._handle = arg
        elif isinstance(arg, tuple):
            if len(arg) == 3:
                # (values, indices, indptr)
                values, indices, indptr = arg
                v_arr = _as_ndarray(values, dtype=dtype or "float64")
                i_arr = _as_ndarray(indices, dtype="int64")
                p_arr = _as_ndarray(indptr, dtype="int64")
                rows = shape[0] if shape else (len(p_arr) - 1)
                cols = shape[1] if shape else int(i_arr.max() + 1 if len(i_arr) > 0 else 0)
                self._handle = _CSRMatrix.create(rows, cols, v_arr._handle, i_arr._handle, p_arr._handle)
            elif len(arg) == 2:
                # (data, (row, col)) COO-style input
                data, (row, col) = arg
                d_arr = _as_ndarray(data, dtype=dtype or "float64")
                r_arr = _as_ndarray(row, dtype="int64")
                c_arr = _as_ndarray(col, dtype="int64")
                rows = shape[0] if shape else int(r_arr.max() + 1 if len(r_arr) > 0 else 0)
                cols = shape[1] if shape else int(c_arr.max() + 1 if len(c_arr) > 0 else 0)
                coo_h = _COOMatrix.create(rows, cols, d_arr._handle, r_arr._handle, c_arr._handle)
                self._handle = coo_h.to_csr()
            else:
                raise ValueError("Tuple argument to csr_matrix must have length 2 or 3")
        elif isinstance(arg, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(arg, dtype=dtype or "float64")
            self._handle = _CSRMatrix.from_dense(arr._handle)
        elif hasattr(arg, "tocsr"):
            scipy_csr = arg.tocsr()
            v_arr = _as_ndarray(scipy_csr.data)
            i_arr = _as_ndarray(scipy_csr.indices, dtype="int64")
            p_arr = _as_ndarray(scipy_csr.indptr, dtype="int64")
            self._handle = _CSRMatrix.create(scipy_csr.shape[0], scipy_csr.shape[1],
                                            v_arr._handle, i_arr._handle, p_arr._handle)
        else:
            raise TypeError(f"Cannot construct csr_matrix from {type(arg)}")

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._handle.rows, self._handle.cols)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def nnz(self) -> int:
        return self._handle.nnz

    @property
    def dtype(self):
        return self._handle.dtype

    @property
    def data(self) -> NDArray:
        return NDArray(self._handle.values)

    @property
    def indices(self) -> NDArray:
        return NDArray(self._handle.indices)

    @property
    def indptr(self) -> NDArray:
        return NDArray(self._handle.indptr)

    def to_dense(self) -> NDArray:
        return NDArray(self._handle.to_dense())

    def toarray(self) -> np.ndarray:
        return self.to_dense().to_numpy()

    def to_numpy(self) -> np.ndarray:
        return self.to_dense().to_numpy()

    def to_coo(self) -> "coo_matrix":
        return coo_matrix(self._handle.to_coo())

    def to_csc(self) -> "csc_matrix":
        return csc_matrix(self._handle.to_csc())

    def to_bsr(self, blocksize: Tuple[int, int] = (2, 2)) -> "bsr_matrix":
        return bsr_matrix(self._handle.to_bsr(blocksize[0], blocksize[1]))

    def transpose(self) -> "csr_matrix":
        return csr_matrix(self._handle.transpose())

    @property
    def T(self) -> "csr_matrix":
        return self.transpose()

    def copy(self) -> "csr_matrix":
        return csr_matrix((self.data.copy(), self.indices.copy(), self.indptr.copy()), shape=self.shape)

    def dot(self, other):
        if isinstance(other, csr_matrix):
            return csr_matrix(_sparse_spgemm(self._handle, other._handle))
        elif isinstance(other, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(other)
            if arr.ndim == 1:
                return NDArray(_sparse_spmv(self._handle, arr._handle))
            elif arr.ndim == 2:
                return NDArray(_sparse_spmm(self._handle, arr._handle))
            else:
                raise ValueError("dot argument must be 1D or 2D")
        else:
            raise TypeError(f"Unsupported operand type for dot: {type(other)}")

    def __matmul__(self, other):
        return self.dot(other)

    def __rmatmul__(self, other):
        if isinstance(other, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(other)
            if arr.ndim == 2:
                return NDArray(_sparse_spmm_dense_sparse(arr._handle, self._handle))
        raise TypeError(f"Unsupported operand for rmatmul: {type(other)}")

    def __add__(self, other):
        if isinstance(other, csr_matrix):
            return csr_matrix(_sparse_add(self._handle, other._handle, 1.0, 1.0))
        raise TypeError(f"Cannot add csr_matrix and {type(other)}")

    def __sub__(self, other):
        if isinstance(other, csr_matrix):
            return csr_matrix(_sparse_add(self._handle, other._handle, 1.0, -1.0))
        raise TypeError(f"Cannot subtract {type(other)} from csr_matrix")

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return csr_matrix(self._handle.scale(float(other)))
        raise TypeError(f"csr_matrix elementwise multiply not supported for {type(other)}")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __neg__(self):
        return self.__mul__(-1.0)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start = key.start or 0
            stop = key.stop if key.stop is not None else self.shape[0]
            return csr_matrix(self._handle.slice_rows(start, stop))
        elif isinstance(key, int):
            if key < 0:
                key += self.shape[0]
            return csr_matrix(self._handle.slice_rows(key, key + 1))
        raise NotImplementedError(f"Indexing key {key} not supported on csr_matrix")

    def __repr__(self):
        return f"<openkl.sparse.csr_matrix shape={self.shape}, nnz={self.nnz}, dtype={self.dtype}>"


class csc_matrix:
    """Compressed Sparse Column (CSC) matrix."""
    __array_priority__ = 1000.0
    __array_ufunc__ = None

    def __init__(self, arg, shape: Optional[Tuple[int, int]] = None, dtype: Optional[str] = None):
        if isinstance(arg, _CSCMatrix):
            self._handle = arg
        elif isinstance(arg, tuple) and len(arg) == 3:
            values, indices, indptr = arg
            v_arr = _as_ndarray(values, dtype=dtype or "float64")
            i_arr = _as_ndarray(indices, dtype="int64")
            p_arr = _as_ndarray(indptr, dtype="int64")
            rows = shape[0] if shape else int(i_arr.max() + 1 if len(i_arr) > 0 else 0)
            cols = shape[1] if shape else (len(p_arr) - 1)
            self._handle = _CSCMatrix.create(rows, cols, v_arr._handle, i_arr._handle, p_arr._handle)
        elif isinstance(arg, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(arg, dtype=dtype or "float64")
            self._handle = _CSCMatrix.from_dense(arr._handle)
        else:
            raise TypeError(f"Cannot construct csc_matrix from {type(arg)}")

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._handle.rows, self._handle.cols)

    @property
    def nnz(self) -> int:
        return self._handle.nnz

    @property
    def dtype(self):
        return self._handle.dtype

    @property
    def data(self) -> NDArray:
        return NDArray(self._handle.values)

    @property
    def indices(self) -> NDArray:
        return NDArray(self._handle.indices)

    @property
    def indptr(self) -> NDArray:
        return NDArray(self._handle.indptr)

    def to_dense(self) -> NDArray:
        return NDArray(self._handle.to_dense())

    def toarray(self) -> np.ndarray:
        return self.to_dense().to_numpy()

    def to_numpy(self) -> np.ndarray:
        return self.toarray()

    def to_csr(self) -> csr_matrix:
        return csr_matrix(self._handle.to_csr())

    def to_coo(self) -> "coo_matrix":
        return coo_matrix(self._handle.to_coo())

    def __repr__(self):
        return f"<openkl.sparse.csc_matrix shape={self.shape}, nnz={self.nnz}, dtype={self.dtype}>"


class coo_matrix:
    """Coordinate Format (COO) matrix."""
    __array_priority__ = 1000.0
    __array_ufunc__ = None

    def __init__(self, arg, shape: Optional[Tuple[int, int]] = None, dtype: Optional[str] = None):
        if isinstance(arg, _COOMatrix):
            self._handle = arg
        elif isinstance(arg, tuple) and len(arg) == 2:
            data, (row, col) = arg
            d_arr = _as_ndarray(data, dtype=dtype or "float64")
            r_arr = _as_ndarray(row, dtype="int64")
            c_arr = _as_ndarray(col, dtype="int64")
            rows = shape[0] if shape else int(r_arr.max() + 1 if len(r_arr) > 0 else 0)
            cols = shape[1] if shape else int(c_arr.max() + 1 if len(c_arr) > 0 else 0)
            self._handle = _COOMatrix.create(rows, cols, d_arr._handle, r_arr._handle, c_arr._handle)
        elif isinstance(arg, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(arg, dtype=dtype or "float64")
            self._handle = _COOMatrix.from_dense(arr._handle)
        else:
            raise TypeError(f"Cannot construct coo_matrix from {type(arg)}")

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._handle.rows, self._handle.cols)

    @property
    def nnz(self) -> int:
        return self._handle.nnz

    @property
    def dtype(self):
        return self._handle.dtype

    @property
    def data(self) -> NDArray:
        return NDArray(self._handle.data)

    @property
    def row(self) -> NDArray:
        return NDArray(self._handle.row)

    @property
    def col(self) -> NDArray:
        return NDArray(self._handle.col)

    def to_dense(self) -> NDArray:
        return NDArray(self._handle.to_dense())

    def toarray(self) -> np.ndarray:
        return self.to_dense().to_numpy()

    def to_numpy(self) -> np.ndarray:
        return self.toarray()

    def to_csr(self) -> csr_matrix:
        return csr_matrix(self._handle.to_csr())

    def to_csc(self) -> csc_matrix:
        return csc_matrix(self._handle.to_csc())

    def __repr__(self):
        return f"<openkl.sparse.coo_matrix shape={self.shape}, nnz={self.nnz}, dtype={self.dtype}>"


class bsr_matrix:
    """Block Sparse Row (BSR) matrix."""
    __array_priority__ = 1000.0
    __array_ufunc__ = None

    def __init__(self, arg, blocksize: Tuple[int, int] = (2, 2)):
        if isinstance(arg, _BSRMatrix):
            self._handle = arg
        elif isinstance(arg, (csr_matrix, _CSRMatrix)):
            h = arg._handle if isinstance(arg, csr_matrix) else arg
            self._handle = h.to_bsr(blocksize[0], blocksize[1])
        elif isinstance(arg, (NDArray, np.ndarray, list)):
            csr = csr_matrix(arg)
            self._handle = csr._handle.to_bsr(blocksize[0], blocksize[1])
        else:
            raise TypeError(f"Cannot construct bsr_matrix from {type(arg)}")

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._handle.rows, self._handle.cols)

    @property
    def blocksize(self) -> Tuple[int, int]:
        return (self._handle.block_r, self._handle.block_c)

    @property
    def num_blocks(self) -> int:
        return self._handle.num_blocks

    @property
    def data(self) -> NDArray:
        return NDArray(self._handle.data)

    @property
    def indices(self) -> NDArray:
        return NDArray(self._handle.indices)

    @property
    def indptr(self) -> NDArray:
        return NDArray(self._handle.indptr)

    def to_dense(self) -> NDArray:
        return NDArray(self._handle.to_dense())

    def toarray(self) -> np.ndarray:
        return self.to_dense().to_numpy()

    def to_numpy(self) -> np.ndarray:
        return self.toarray()

    def to_csr(self) -> csr_matrix:
        return csr_matrix(self._handle.to_csr())

    def dot(self, other):
        if isinstance(other, (NDArray, np.ndarray, list)):
            arr = _as_ndarray(other)
            if arr.ndim == 2:
                return NDArray(_sparse_bsr_spmm(self._handle, arr._handle))
        raise TypeError(f"Unsupported operand for bsr dot: {type(other)}")

    def __matmul__(self, other):
        return self.dot(other)

    def __repr__(self):
        return f"<openkl.sparse.bsr_matrix shape={self.shape}, blocksize={self.blocksize}, num_blocks={self.num_blocks}>"


def eye(n: int, dtype: str = "float64") -> csr_matrix:
    """Create an n x n identity CSR matrix."""
    dt = DataType.Float32 if dtype in ("float32", "f4") else DataType.Float64
    return csr_matrix(_CSRMatrix.eye(n, dt))


def diags(diagonals, offsets=0, shape=None, dtype=None) -> csr_matrix:
    """Construct a sparse matrix from diagonals."""
    d_arr = _as_ndarray(diagonals, dtype=dtype or "float64")
    return csr_matrix(_CSRMatrix.diags(d_arr._handle, int(offsets)))
