import pytest
import time
import urllib.request
import json
import openkl as okl
from openkl.serve import MicroServer, HttpRequest, HttpResponse, serve


def test_micro_server_in_process_predict():
    """Verify in-process HTTP dispatch and handler processing without socket overhead."""
    def dummy_model(inputs):
        return [x * 2.0 + 1.0 for x in inputs]

    server = MicroServer(handler=dummy_model)
    req = HttpRequest()
    req.method = "POST"
    req.path = "/predict"
    req.content_type = "application/json"
    req.body = '{"inputs": [1.0, 2.0, 3.5]}'

    resp = server.process_request(req)
    assert resp.status_code == 200
    assert "application/json" in resp.content_type
    
    data = json.loads(resp.body)
    assert "outputs" in data
    assert data["outputs"] == [3.0, 5.0, 8.0]
    assert data["batch_size"] == 3


def test_micro_server_binary_tensor_payload():
    """Verify binary raw float tensor protocol for sub-microsecond serving."""
    def tensor_double(inputs):
        return [val * 3.0 for val in inputs]

    server = MicroServer(handler=tensor_double)
    req = HttpRequest()
    req.method = "POST"
    req.path = "/predict"
    req.content_type = "application/octet-stream"
    req.tensor_payload = [10.0, 20.0, 30.0, 40.0]

    resp = server.process_request(req)
    assert resp.status_code == 200
    assert resp.content_type == "application/octet-stream"
    assert resp.tensor_payload == [30.0, 60.0, 90.0, 120.0]


def test_micro_server_socket_lifecycle_and_http_requests():
    """Verify live TCP/HTTP socket listener, request handling, and graceful shutdown."""
    def predict_fn(inputs):
        return [x + 100.0 for x in inputs]

    test_port = 18889
    server = MicroServer(handler=predict_fn, host="127.0.0.1", port=test_port)
    assert not server.is_running()
    
    started = server.start()
    assert started
    assert server.is_running()

    try:
        # Send HTTP GET /health
        time.sleep(0.05)  # Let event loop start
        url_health = f"http://127.0.0.1:{test_port}/health"
        req = urllib.request.Request(url_health, method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as response:
            assert response.status == 200
            data = json.loads(response.read().decode())
            assert data.get("status") == "healthy"

        # Send HTTP POST /predict with JSON
        url_predict = f"http://127.0.0.1:{test_port}/predict"
        payload = json.dumps({"inputs": [1.0, 2.0, 3.0]}).encode("utf-8")
        req = urllib.request.Request(
            url_predict,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=2.0) as response:
            assert response.status == 200
            data = json.loads(response.read().decode())
            assert data.get("outputs") == [101.0, 102.0, 103.0]

        stats = server.get_stats()
        assert stats.total_requests_served >= 2
    finally:
        server.stop()
        assert not server.is_running()


def test_serve_convenience_function():
    """Verify high-level okl.serve convenience wrapper."""
    class DummyModel:
        def predict(self, x):
            return x * 10.0

    model = DummyModel()
    server = serve(model, port=18890)
    try:
        assert server.is_running()
        url = "http://127.0.0.1:18890/predict"
        payload = json.dumps({"inputs": [5.0]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode())
            assert data["outputs"] == [50.0]
    finally:
        server.stop()
