"""
OpenKL Zero-Copy WebGPU & WebAssembly (Wasm 2.0 / SIMD128) Browser Lakehouse Engine (openkl.web).

Provides browser-native analytical execution using WebGPU compute pipelines (WGSL)
and Wasm SIMD128 vector kernels with remote S3/GCS Range-request Parquet streaming.
"""

from typing import List, Optional, Tuple, Union, Dict, Any
from .. import _openkl

# Re-export core classes
WebGPUWorkgroupSize = _openkl.WebGPUWorkgroupSize
WGSLShaderGenerator = _openkl.WGSLShaderGenerator
WebQueryTelemetry = _openkl.WebQueryTelemetry
WebViewerOptions = _openkl.WebViewerOptions
WebLakehouseSession = _openkl.WebLakehouseSession


def create_web_session() -> WebLakehouseSession:
    """Create a new WebLakehouseSession for in-browser/Wasm query management."""
    return WebLakehouseSession()


class WebAccessor:
    """DataFrame accessor for WebGPU and browser Lakehouse export (df.web)."""

    def __init__(self, df):
        self._df = df

    def session(self, table_name: str = "current_df") -> WebLakehouseSession:
        """Create a WebLakehouseSession initialized with this DataFrame."""
        sess = WebLakehouseSession()
        sess.register_table(table_name, self._df._tbl)
        return sess

    def export_html(
        self,
        output_path: Optional[str] = None,
        title: str = "OpenKL In-Browser Lakehouse",
        enable_webgpu: bool = True,
        enable_wasm_simd: bool = True,
        page_size: int = 50,
        theme: str = "dark",
        include_charts: bool = True,
    ) -> str:
        """
        Export a standalone, interactive HTML5+WebGPU+Wasm dashboard for this DataFrame.

        Parameters
        ----------
        output_path : Optional[str]
            File path to save the HTML document. If None, returns HTML string.
        title : str
            Title header for the dashboard.
        enable_webgpu : bool
            Embed WebGPU WGSL compute shader for in-browser GPU acceleration.
        enable_wasm_simd : bool
            Enable Wasm SIMD128 vector execution fallback.
        page_size : int
            Number of rows displayed per page in the web table.
        theme : str
            'dark' or 'light'.
        include_charts : bool
            Include SVG charts and metrics overview.

        Returns
        -------
        str
            The complete self-contained HTML document.
        """
        opts = WebViewerOptions()
        opts.title = title
        opts.enable_webgpu = enable_webgpu
        opts.enable_wasm_simd = enable_wasm_simd
        opts.page_size = page_size
        opts.theme = theme
        opts.include_charts = include_charts

        sess = self.session(table_name="data")
        html_content = sess.export_standalone_html("data", opts)

        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)

        return html_content
