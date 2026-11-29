import asyncio
import threading
import concurrent.futures
import openkl as okl
from openkl import array as ka, klarray as kla, numpy as knp

GPU_DEVICE_NAMES = ("metal", "cuda", "gpu") if (okl.is_metal_available() or okl.is_cuda_available()) else ("cpu",)

def test_sync_device_context():
    prev = okl.get_device()
    try:
        okl.set_device("cpu")
        assert okl.get_device() == "cpu"
        
        with okl.device("gpu"):
            assert okl.get_device() == "gpu"
            arr = ka.zeros((8, 8))
            assert arr.device.lower() in GPU_DEVICE_NAMES
            
            with okl.device("cpu"):
                assert okl.get_device() == "cpu"
                arr_cpu = ka.zeros((8, 8))
                assert arr_cpu.device.lower() == "cpu"
            
            # Restores to gpu
            assert okl.get_device() == "gpu"
            
        # Restores to cpu
        assert okl.get_device() == "cpu"
    finally:
        okl.set_device(prev)

def test_async_device_context():
    async def _runner():
        prev = okl.get_device()
        try:
            okl.set_device("cpu")
            assert okl.get_device() == "cpu"
            
            async with okl.device("gpu"):
                assert okl.get_device() == "gpu"
                arr = kla.ones((4, 4))
                assert arr.device.lower() in GPU_DEVICE_NAMES
                
                await asyncio.sleep(0.01)
                assert okl.get_device() == "gpu"
                
            assert okl.get_device() == "cpu"
        finally:
            okl.set_device(prev)
    asyncio.run(_runner())

def test_asyncio_interleaved_coroutines_isolation():
    """Verify that multiple concurrent async coroutines sharing the same event loop
    maintain strictly isolated device contexts without cross-task pollution."""
    async def _runner():
        prev = okl.get_device()
        okl.set_device("cpu")
        
        cpu_checks = []
        gpu_checks = []
        
        async def worker_cpu(task_id: int):
            async with okl.device("cpu"):
                for _ in range(10):
                    cpu_checks.append(okl.get_device() == "cpu")
                    arr = ka.zeros((4, 4))
                    cpu_checks.append(arr.device.lower() == "cpu")
                    await asyncio.sleep(0.002)
                    
        async def worker_gpu(task_id: int):
            async with okl.device("gpu"):
                for _ in range(10):
                    gpu_checks.append(okl.get_device() == "gpu")
                    arr = ka.zeros((4, 4))
                    gpu_checks.append(arr.device.lower() in GPU_DEVICE_NAMES)
                    await asyncio.sleep(0.002)

        try:
            tasks = []
            for i in range(5):
                tasks.append(worker_cpu(i))
                tasks.append(worker_gpu(i))
                
            await asyncio.gather(*tasks)
            
            assert len(cpu_checks) == 5 * 10 * 2
            assert len(gpu_checks) == 5 * 10 * 2
            assert all(cpu_checks), "CPU coroutines suffered context leakage from GPU tasks!"
            assert all(gpu_checks), "GPU coroutines suffered context leakage from CPU tasks!"
        finally:
            okl.set_device(prev)
    asyncio.run(_runner())

def test_32_concurrent_threads_no_leakage():
    """Stress test with 32 concurrent OS threads asserting 0% device leakage across threads."""
    prev = okl.get_device()
    okl.set_device("cpu")
    
    results = {}
    
    def thread_worker(thread_idx: int):
        # Even threads use 'cpu', odd threads use 'gpu'
        target = "cpu" if (thread_idx % 2 == 0) else "gpu"
        checks = []
        with okl.device(target):
            for _ in range(50):
                cur = okl.get_device()
                checks.append(cur == target)
                arr = ka.empty((8, 8), dtype="float32")
                if target == "cpu":
                    checks.append(arr.device.lower() == "cpu")
                else:
                    checks.append(arr.device.lower() in GPU_DEVICE_NAMES)
        results[thread_idx] = all(checks)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(thread_worker, i) for i in range(32)]
            concurrent.futures.wait(futures)
            for f in futures:
                f.result()
                
        assert len(results) == 32
        assert all(results.values()), f"Device state leaked across concurrent threads! Results: {results}"
    finally:
        okl.set_device(prev)

def test_cpp_tls_bindings():
    from openkl import _openkl
    
    _openkl.reset_thread_device()
    initial = _openkl.get_thread_device()
    assert initial in ("cpu", "metal", "cuda", "auto")
    
    _openkl.push_thread_device("cpu")
    assert _openkl.get_thread_device() == "cpu"
    
    _openkl.push_thread_device("metal" if _openkl.is_metal_available() else "cpu")
    if _openkl.is_metal_available():
        assert _openkl.get_thread_device() == "metal"
        
    _openkl.pop_thread_device()
    assert _openkl.get_thread_device() == "cpu"
    
    _openkl.reset_thread_device()
