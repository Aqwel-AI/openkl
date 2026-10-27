"""
Unit and integration test suite for Phase 313:
Pure C++ Zero-Copy GGUF (v1-v3) & Safetensors Fast Direct Loader.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl


class TestPhase313FastModelLoader:

    @pytest.fixture(autouse=True)
    def setup_tmpdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.tmpdir = tmpdir
            yield

    def test_safetensors_synthetic_write_and_zero_copy_load(self):
        safetensors_path = os.path.join(self.tmpdir, "model.safetensors")

        # 1. Create source test weights
        w1_data = np.arange(100, dtype=np.float32).reshape(10, 10)
        w2_data = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(4, 8)
        bias_data = np.array([1, 2, 3, 4], dtype=np.int32)

        tensors = {
            "model.layers.0.weight": okl.array(w1_data),
            "model.layers.0.proj": okl.array(w2_data),
            "model.layers.0.bias": okl.array(bias_data),
        }
        meta = {
            "format": "pt",
            "openkl_version": "3.13.0",
            "model_type": "transformer"
        }

        # 2. Save via FastModelLoader C++ engine
        native_tensors = {k: getattr(v, "_handle", v) for k, v in tensors.items()}
        okl._openkl.FastModelLoader.save_dummy_safetensors(safetensors_path, native_tensors, meta)
        assert os.path.exists(safetensors_path)

        # 3. Direct Zero-Copy Load
        loader = okl.load_safetensors_fast(safetensors_path)
        assert loader.is_open
        assert loader.format == "Safetensors"
        assert loader.tensor_count == 3
        assert set(loader.tensor_names) == set(tensors.keys())

        # Check metadata
        assert loader.has_metadata("format")
        assert loader.get_metadata("format") == "pt"
        assert loader.get_metadata("openkl_version") == "3.13.0"

        # Check tensor recovery
        w1_loaded = loader["model.layers.0.weight"]
        assert w1_loaded.shape == (10, 10)
        np.testing.assert_allclose(np.array(w1_loaded), w1_data, rtol=1e-5)

        w2_loaded = loader.get_tensor("model.layers.0.proj")
        assert w2_loaded.shape == (4, 8)
        np.testing.assert_allclose(np.array(w2_loaded), w2_data, rtol=1e-5)

        bias_loaded = loader["model.layers.0.bias"]
        assert bias_loaded.shape == (4,)
        np.testing.assert_array_equal(np.array(bias_loaded), bias_data)

        # Query metadata offset
        t_meta = loader.get_tensor_meta("model.layers.0.weight")
        assert t_meta.size_in_bytes == 100 * 4
        assert t_meta.byte_offset > 8

        loader.close()
        assert not loader.is_open

    def test_gguf_v2_v3_synthetic_write_and_load(self):
        for version in (2, 3):
            gguf_path = os.path.join(self.tmpdir, f"model_v{version}.gguf")

            # Synthetic model tensors
            tok_emb = np.random.randn(50, 16).astype(np.float32)
            attn_q = np.random.randn(16, 16).astype(np.float32)

            tensors = {
                "token_embd.weight": okl.array(tok_emb),
                "blk.0.attn_q.weight": okl.array(attn_q),
            }
            metadata = {
                "general.architecture": "llama",
                "general.name": "Llama-3-Tiny",
                "llama.context_length": "2048",
            }

            native_tensors = {k: getattr(v, "_handle", v) for k, v in tensors.items()}
            okl._openkl.FastModelLoader.save_dummy_gguf(gguf_path, version, native_tensors, metadata)
            assert os.path.exists(gguf_path)

            # Load via okl.load_gguf
            loader = okl.load_gguf(gguf_path)
            assert loader.is_open
            assert loader.format == f"GGUF_v{version}"
            assert loader.tensor_count == 2
            assert "token_embd.weight" in loader
            assert "blk.0.attn_q.weight" in loader

            # Verify Metadata
            assert loader.get_metadata("general.architecture") == "llama"
            assert loader.get_metadata("general.name") == "Llama-3-Tiny"

            # Verify Tensor Data
            loaded_emb = loader["token_embd.weight"]
            assert loaded_emb.shape == (50, 16)
            np.testing.assert_allclose(np.array(loaded_emb), tok_emb, rtol=1e-5)

            loaded_q = loader["blk.0.attn_q.weight"]
            assert loaded_q.shape == (16, 16)
            np.testing.assert_allclose(np.array(loaded_q), attn_q, rtol=1e-5)

            loader.close()

    def test_gguf_v1_compatibility(self):
        gguf_path = os.path.join(self.tmpdir, "model_v1.gguf")

        w = np.linspace(0.0, 10.0, 24, dtype=np.float32).reshape(6, 4)
        tensors = {"layer0.weight": okl.array(w)}
        metadata = {"version_tag": "legacy_v1"}

        native_tensors = {k: getattr(v, "_handle", v) for k, v in tensors.items()}
        okl._openkl.FastModelLoader.save_dummy_gguf(gguf_path, 1, native_tensors, metadata)

        loader = okl.load_gguf(gguf_path)
        assert loader.format == "GGUF_v1"
        assert loader.tensor_count == 1
        assert loader.get_metadata("version_tag") == "legacy_v1"
        np.testing.assert_allclose(np.array(loader["layer0.weight"]), w, rtol=1e-5)
        loader.close()

    def test_auto_format_detection_and_exceptions(self):
        # 1. Non-existent file
        with pytest.raises(RuntimeError):
            okl.FastModelLoader.load("/nonexistent/path/to/model.safetensors")

        # 2. Corrupt file
        bad_path = os.path.join(self.tmpdir, "corrupt.bin")
        with open(bad_path, "wb") as f:
            f.write(b"NOT_A_VALID_MODEL_HEADER")

        with pytest.raises(RuntimeError):
            okl.FastModelLoader.load(bad_path)

        # 3. Key not found exception
        st_path = os.path.join(self.tmpdir, "valid.safetensors")
        tensors = {"test_w": okl.array(np.ones((2, 2), dtype=np.float32))}
        native_tensors = {k: getattr(v, "_handle", v) for k, v in tensors.items()}
        okl._openkl.FastModelLoader.save_dummy_safetensors(st_path, native_tensors)

        loader = okl.FastModelLoader.load(st_path)
        assert "test_w" in loader
        assert "unknown_tensor" not in loader
        with pytest.raises(Exception):
            _ = loader["unknown_tensor"]
        with pytest.raises(Exception):
            _ = loader.get_metadata("nonexistent_meta_key")
        loader.close()
