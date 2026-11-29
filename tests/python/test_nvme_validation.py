import numpy as np
import pytest

import openkl as okl
from openkl.storage.nvme_stream import NVMeStreamReader, write_nvme


@pytest.mark.parametrize("direct", [False, True])
def test_nvme_unaligned_batches_and_odd_tail(tmp_path, direct):
    path = tmp_path / "odd.okls"
    expected = np.arange(1031, dtype=np.float64)
    write_nvme(str(path), okl.DataFrame({"value": expected}))
    reader = NVMeStreamReader(str(path), batch_size=257, direct_io=direct, enable_gpu_direct=False)
    actual = np.concatenate([batch["value"].to_numpy() for batch in reader])
    np.testing.assert_array_equal(actual, expected)
    assert reader.stats["total_rows_streamed"] == len(expected)
    assert reader.stats["io_uring_used"] is False


def test_nvme_rejects_short_payload(tmp_path):
    path = tmp_path / "truncated.okls"
    write_nvme(str(path), okl.DataFrame({"value": np.arange(100, dtype=np.float64)}))
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 7)
    reader = NVMeStreamReader(str(path), direct_io=False, enable_gpu_direct=False)
    with pytest.raises(RuntimeError, match="Incomplete read"):
        next(reader)


def test_nvme_rejects_zero_batch_size(tmp_path):
    path = tmp_path / "valid.okls"
    write_nvme(str(path), okl.DataFrame({"value": np.arange(3, dtype=np.float64)}))
    with pytest.raises(ValueError, match="positive"):
        NVMeStreamReader(str(path), batch_size=0)
