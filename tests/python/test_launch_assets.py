"""
Tests for Launch Assets Verification.
Validates presence, dimensions, formats, and integrity of all launch graphics.
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
WEB_ASSETS = REPO_ROOT / "openkl.aqwelai.xyz" / "public" / "assets"


def test_asset_files_exist():
    required_files = [
        "openkl-logo.svg",
        "openkl-logo.png",
        "openkl-banner.svg",
        "openkl-banner.png",
        "openkl-architecture.svg",
        "openkl-architecture.png",
        "openkl-benchmark-comparison.svg",
        "openkl-benchmark-comparison.png",
        "og-social-preview.svg",
        "og-social-preview.png",
        "openkl-demo.gif",
    ]
    # The website is maintained separately and need not exist in this checkout.
    target_dirs = [ASSETS_DIR, DOCS_ASSETS]
    if WEB_ASSETS.parent.exists():
        target_dirs.append(WEB_ASSETS)
    for target_dir in target_dirs:
        assert target_dir.exists(), f"Directory missing: {target_dir}"
        for fname in required_files:
            fpath = target_dir / fname
            assert fpath.exists(), f"Missing {fname} in {target_dir}"
            assert fpath.stat().st_size > 0, f"File {fname} is empty"


def test_raster_dimensions():
    # Banner must be standard OG 1200x630
    banner = Image.open(ASSETS_DIR / "openkl-banner.png")
    assert banner.size == (1200, 630)

    # Social preview must be standard OG 1200x630
    og = Image.open(ASSETS_DIR / "og-social-preview.png")
    assert og.size == (1200, 630)

    # Logo must be square
    logo = Image.open(ASSETS_DIR / "openkl-logo.png")
    assert logo.size == (512, 512)

    # Architecture diagram must be high resolution
    arch = Image.open(ASSETS_DIR / "openkl-architecture.png")
    assert arch.size == (1600, 950)

    # Demo GIF must be animated with multiple frames
    gif = Image.open(ASSETS_DIR / "openkl-demo.gif")
    assert gif.is_animated
    assert gif.n_frames >= 10


def test_svg_validity():
    svgs = [
        ASSETS_DIR / "openkl-logo.svg",
        ASSETS_DIR / "openkl-banner.svg",
        ASSETS_DIR / "openkl-architecture.svg",
        ASSETS_DIR / "openkl-benchmark-comparison.svg",
        ASSETS_DIR / "og-social-preview.svg",
    ]
    for s in svgs:
        tree = ET.parse(s)
        root = tree.getroot()
        assert "svg" in root.tag.lower()
