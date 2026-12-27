"""Optional ONNX Runtime and OpenVINO CPU runtime adapters."""

from __future__ import annotations

import importlib.util
import platform
from typing import Any

import numpy as np

ORT_LEVEL_NAMES = (
    "ort_disable_all",
    "ort_enable_basic",
    "ort_enable_extended",
    "ort_enable_all",
)
OV_NAME = "openvino_cpu"


class RuntimeUnavailable(RuntimeError):
    """Raised when a requested CPU runtime is not installed."""


def runtimes_installed() -> bool:
    return (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("openvino") is not None
    )


def runtime_info() -> dict[str, Any]:
    """Describe installed runtimes and host CPU without importing heavy modules."""

    import importlib.metadata as metadata

    def version(dist: str) -> str | None:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    cpu_name = None
    try:
        import openvino as ov

        core = ov.Core()
        cpu_name = core.get_property("CPU", "FULL_DEVICE_NAME")
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name,
        "packages": {
            "numpy": version("numpy"),
            "onnx": version("onnx"),
            "onnxruntime": version("onnxruntime"),
            "openvino": version("openvino"),
        },
    }


def run_ort(model_bytes: bytes, feeds: dict[str, np.ndarray], level: str) -> np.ndarray:
    """Run one ONNX model with a pinned ONNX Runtime CPU optimization level."""

    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - optional runtime path
        raise RuntimeUnavailable("onnxruntime is not installed; install [runtimes]") from exc
    levels = {
        "ort_disable_all": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "ort_enable_basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "ort_enable_extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "ort_enable_all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    if level not in levels:
        raise ValueError(f"unknown ORT level: {level}")
    options = ort.SessionOptions()
    options.graph_optimization_level = levels[level]
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model_bytes, options, providers=["CPUExecutionProvider"]
    )
    result = session.run(None, feeds)
    return np.asarray(result[0])


_OV_CORE: Any | None = None


def _openvino_core() -> Any:
    global _OV_CORE
    if _OV_CORE is None:
        try:
            import openvino as ov
        except ImportError as exc:  # pragma: no cover - optional runtime path
            raise RuntimeUnavailable("openvino is not installed; install [runtimes]") from exc
        _OV_CORE = ov.Core()
    return _OV_CORE


def run_openvino(model_bytes: bytes, feeds: dict[str, np.ndarray]) -> np.ndarray:
    """Compile and run one ONNX model on OpenVINO CPU (default config)."""

    core = _openvino_core()
    model = core.read_model(model=model_bytes)
    compiled = core.compile_model(model, "CPU")
    result = compiled(feeds)
    return np.asarray(result[compiled.output(0)])
