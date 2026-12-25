"""Shared ONNX Runtime CPU session options helper."""

from __future__ import annotations

import onnxruntime as ort


def make_onnx_session_options(num_threads: int = 1) -> ort.SessionOptions:
    """Create optimized CPU SessionOptions with busy-spinning disabled to keep idle CPU low."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        try:
            opts.add_session_config_entry(key, "0")
        except Exception:
            pass
    return opts
