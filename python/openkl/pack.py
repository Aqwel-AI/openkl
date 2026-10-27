"""
OpenKL Sub-2MB Self-Contained Deployment Packager (openkl.pack).
Phase 316: Compiles computational graphs directly into stripped bare-metal standalone executables (< 2MB).
"""

from typing import List, Dict, Any, Optional, Union
import os
import subprocess
import numpy as np

try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

PackActivationType = getattr(_openkl, "PackActivationType", None)
PackLayerSpec = getattr(_openkl, "PackLayerSpec", None)
PackModelSpec = getattr(_openkl, "PackModelSpec", None)
ModelSpec = PackModelSpec
_NativePackager = getattr(_openkl, "Packager", None)
Packager = _NativePackager


def _parse_act(act_str: str):
    s = str(act_str).lower()
    if s == "relu":
        return PackActivationType.ReLU
    elif s == "gelu":
        return PackActivationType.GELU
    elif s == "sigmoid":
        return PackActivationType.Sigmoid
    elif s == "tanh":
        return PackActivationType.Tanh
    return getattr(PackActivationType, "None")


def build_model_spec(
    layers: List[Dict[str, Any]],
    model_name: str = "openkl_model",
) -> Any:
    """Build a native PackModelSpec from Python dictionaries."""
    spec = PackModelSpec()
    spec.model_name = model_name
    if not layers:
        raise ValueError("Cannot package empty model with 0 layers")

    spec.input_dim = int(layers[0]["in_features"])
    spec.output_dim = int(layers[-1]["out_features"])

    for idx, l in enumerate(layers):
        lspec = PackLayerSpec()
        lspec.name = l.get("name", f"layer_{idx}")
        lspec.in_features = int(l["in_features"])
        lspec.out_features = int(l["out_features"])
        lspec.activation = _parse_act(l.get("activation", "none"))

        w = np.array(l["weights"], dtype=np.float32).flatten()
        lspec.weights = w.tolist()

        if "bias" in l and l["bias"] is not None:
            lspec.has_bias = True
            b = np.array(l["bias"], dtype=np.float32).flatten()
            lspec.bias = b.tolist()
        else:
            lspec.has_bias = False

        spec.add_layer(lspec)

    return spec


def export_standalone(
    model: Union[Any, List[Dict[str, Any]]],
    output_path: str = "model_app",
    model_name: str = "openkl_model",
) -> Dict[str, Any]:
    """
    Phase 316: Compile an OpenKL neural model into a sub-2MB self-contained executable.
    
    Parameters
    ----------
    model : nn.Module, list of layer dicts, or PackModelSpec
    output_path : str
        Target standalone executable path.
    model_name : str
        Identifier name for the packaged model.

    Returns
    -------
    dict with "binary_path", "size_bytes", "size_mb"
    """
    if isinstance(model, PackModelSpec):
        spec = model
    elif isinstance(model, list):
        spec = build_model_spec(model, model_name)
    elif hasattr(model, "layers"): # Sequential or custom model
        layer_list = []
        for idx, mod in enumerate(model.layers):
            w = getattr(mod, "weight", None)
            if w is None and hasattr(mod, "weights"):
                w = mod.weights
            if w is None:
                continue
            w_arr = np.array(w)
            b = getattr(mod, "bias", None)
            b_arr = np.array(b) if b is not None else None
            in_dim = w_arr.shape[0] if w_arr.ndim == 2 else w_arr.size
            out_dim = w_arr.shape[1] if w_arr.ndim == 2 else 1
            act = getattr(mod, "activation", "none")
            layer_list.append({
                "name": f"layer_{idx}",
                "in_features": in_dim,
                "out_features": out_dim,
                "activation": act,
                "weights": w_arr,
                "bias": b_arr
            })
        spec = build_model_spec(layer_list, model_name)
    elif hasattr(model, "weight"): # Single Linear layer
        w_arr = np.array(model.weight)
        b = getattr(model, "bias", None)
        b_arr = np.array(b) if b is not None else None
        in_dim = w_arr.shape[0] if w_arr.ndim == 2 else w_arr.size
        out_dim = w_arr.shape[1] if w_arr.ndim == 2 else 1
        spec = build_model_spec([{
            "name": "layer_0",
            "in_features": in_dim,
            "out_features": out_dim,
            "weights": w_arr,
            "bias": b_arr
        }], model_name)
    else:
        raise TypeError(f"Unsupported model type for export_standalone: {type(model)}")

    ok = _NativePackager.export_standalone(spec, str(output_path))
    if not ok:
        raise RuntimeError(f"Failed to compile standalone binary to {output_path}")

    sz = _NativePackager.get_binary_size_bytes(str(output_path))
    return {
        "binary_path": os.path.abspath(output_path),
        "size_bytes": sz,
        "size_mb": sz / (1024.0 * 1024.0),
        "input_dim": spec.input_dim,
        "output_dim": spec.output_dim
    }


def run_standalone(binary_path: str, inputs: Optional[List[float]] = None) -> List[float]:
    """Execute packaged standalone binary and return parsed output vector."""
    cmd = [binary_path]
    if inputs is not None:
        cmd.extend([str(x) for x in inputs])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    out = proc.stdout
    # Parse output: [OPENKL_STANDALONE_OUTPUT] 1.2,3.4,5.6 [LATENCY_US: ...]
    for line in out.splitlines():
        if "[OPENKL_STANDALONE_OUTPUT]" in line:
            payload = line.split("[OPENKL_STANDALONE_OUTPUT]")[1].split("[LATENCY_US")[0].strip()
            if payload:
                return [float(x.strip()) for x in payload.split(",")]
    return []
