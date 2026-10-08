#!/usr/bin/env python3
"""
Example 10: Multi-Modal Columnar Tensor Decoding & Feature Pipeline.
Demonstrates storing binary image assets directly in columnar DataFrames,
decoding them into normalized float32 multi-dimensional tensors, and extracting
features for downstream PyTorch / JAX machine learning models.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl


def create_synthetic_bmp_blob(width: int = 64, height: int = 48) -> bytes:
    """Create a minimal synthetic valid BMP byte buffer matching Phase 33 engine specifications."""
    return (
        b'BM' + (0).to_bytes(16, 'little') +
        (width).to_bytes(4, 'little') +
        (height).to_bytes(4, 'little') +
        (1).to_bytes(2, 'little') +
        (24).to_bytes(2, 'little') +
        b'\x00' * 24
    )


def main():
    print("=== Example 10: Multi-Modal Columnar Tensor Pipeline ===")

    n_samples = 100
    print(f"Synthesizing {n_samples} multi-modal records with binary image blobs...")

    # Generate image blobs and metadata
    image_blobs = [create_synthetic_bmp_blob(64, 48) for _ in range(n_samples)]
    labels = ["tumor" if i % 2 == 0 else "benign" for i in range(n_samples)]
    patient_ids = [f"PATIENT_{i:04d}" for i in range(n_samples)]

    df_modal = okl.DataFrame({
        "patient_id": patient_ids,
        "label": labels,
        "image_bytes": image_blobs,
    })

    print(f"Loaded DataFrame with {len(df_modal)} records containing binary image columns.")

    # 1. Zero-Copy Header Inspection & Metadata Extraction
    metadata_list = df_modal.media.metadata("image_bytes")
    print(f"\nExtracted Header Metadata for Sample 0:")
    print(f"  Format  : {metadata_list[0]['format']}")
    print(f"  Width   : {metadata_list[0]['width']} px")
    print(f"  Height  : {metadata_list[0]['height']} px")
    print(f"  Channels: {metadata_list[0]['channels']}")

    # 2. Batch Decoding to Normalized Float32 Tensors (N, H, W, C) in [0.0, 1.0]
    tensors = df_modal.media.decode_images("image_bytes", target_w=16, target_h=16)
    print(f"\nBatch Decoded Tensor Shape: {tensors.shape} (dtype: {tensors.dtype})")
    print(f"Tensor value range: [{tensors.min():.2f}, {tensors.max():.2f}]")

    # 3. Vectorized Feature Extraction (8-dim spatial energy vectors)
    features_df = df_modal.media.extract_features("image_bytes", feature_dim=8)
    print(f"\nExtracted 8-dimensional Feature Vectors directly into Columnar DataFrame:")
    print(features_df.head(3))

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
