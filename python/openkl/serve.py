"""In-Engine Microsecond Asynchronous Serving Module.
Zero-dependency HTTP/WebSocket inference server with micro-batching.
"""

from typing import Callable, List, Optional, Union
import json
from ._openkl import (
    MicroServer as _NativeMicroServer,
    ServerConfig as _NativeServerConfig,
    ServerStats as _NativeServerStats,
    HttpRequest as _NativeHttpRequest,
    HttpResponse as _NativeHttpResponse,
)
import numpy as np


class ServerConfig(_NativeServerConfig):
    pass


class ServerStats(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


class HttpRequest(_NativeHttpRequest):
    pass


class HttpResponse(_NativeHttpResponse):
    pass


class MicroServer:
    """Zero-dependency C++ MicroServer with async event multiplexing and adaptive batching."""

    def __init__(
        self,
        handler: Optional[Callable[[List[float]], List[float]]] = None,
        batch_handler: Optional[Callable[[List[List[float]]], List[List[float]]]] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        worker_threads: int = 4,
        batch_timeout_us: int = 50,
        max_batch_size: int = 64,
    ):
        config = _NativeServerConfig()
        config.host = host
        config.port = port
        config.worker_threads = worker_threads
        config.batch_timeout_us = batch_timeout_us
        config.max_batch_size = max_batch_size

        self._server = _NativeMicroServer(config)
        self._handler = handler
        self._batch_handler = batch_handler

        if handler is not None:
            self._server.set_handler(handler)
        if batch_handler is not None:
            self._server.set_batch_handler(batch_handler)

    def set_handler(self, handler: Callable[[List[float]], List[float]]):
        self._handler = handler
        self._server.set_handler(handler)

    def set_batch_handler(self, batch_handler: Callable[[List[List[float]]], List[List[float]]]):
        self._batch_handler = batch_handler
        self._server.set_batch_handler(batch_handler)

    def start(self) -> bool:
        return self._server.start()

    def stop(self):
        self._server.stop()

    def is_running(self) -> bool:
        val = self._server.is_running
        return val() if callable(val) else bool(val)

    @property
    def host(self) -> str:
        return self._server.host

    @property
    def port(self) -> int:
        return self._server.port

    def get_stats(self) -> ServerStats:
        return ServerStats(self._server.get_stats())

    def reset_stats(self):
        self._server.reset_stats()

    def process_request(self, req: _NativeHttpRequest) -> _NativeHttpResponse:
        return self._server.process_request(req)


def serve(
    model_or_fn: Union[Callable, object],
    host: str = "127.0.0.1",
    port: int = 8080,
    batch_timeout_us: int = 50,
    max_batch_size: int = 64,
    worker_threads: int = 4,
) -> MicroServer:
    """Launches an asynchronous microsecond HTTP inference server for a model or handler function."""
    if callable(model_or_fn):
        def wrapper(inputs: List[float]) -> List[float]:
            out = model_or_fn(inputs)
            if hasattr(out, "tolist"):
                return list(out.tolist())
            return list(out)
        server = MicroServer(
            handler=wrapper,
            host=host,
            port=port,
            batch_timeout_us=batch_timeout_us,
            max_batch_size=max_batch_size,
            worker_threads=worker_threads,
        )
    elif hasattr(model_or_fn, "predict"):
        def wrapper(inputs: List[float]) -> List[float]:
            arr = np.array(inputs, dtype=np.float32)
            out = model_or_fn.predict(arr)
            if hasattr(out, "tolist"):
                return list(out.tolist())
            return list(out)
        server = MicroServer(
            handler=wrapper,
            host=host,
            port=port,
            batch_timeout_us=batch_timeout_us,
            max_batch_size=max_batch_size,
            worker_threads=worker_threads,
        )
    elif hasattr(model_or_fn, "forward"):
        def wrapper(inputs: List[float]) -> List[float]:
            arr = np.array(inputs, dtype=np.float32)
            out = model_or_fn.forward(arr)
            if hasattr(out, "tolist"):
                return list(out.tolist())
            return list(out)
        server = MicroServer(
            handler=wrapper,
            host=host,
            port=port,
            batch_timeout_us=batch_timeout_us,
            max_batch_size=max_batch_size,
            worker_threads=worker_threads,
        )
    else:
        raise ValueError("model_or_fn must be callable or provide predict()/forward() method")

    server.start()
    return server
