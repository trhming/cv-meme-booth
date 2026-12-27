"""AMD Face Lens conversion and guarded inference. Imported only by NPU workers."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile

import numpy as np


# The last residual add of stage 3 has a compact 256 x 8 x 8 output.
BOUNDARY = "/model/backbone/blocks/blocks.3/blocks.3.5/Add_output_0"


def tail_path(prefix: Path) -> Path:
    return prefix.with_suffix(".tail.onnx")


def _ranges(prefix, samples):
    """Measure activation ranges on calibration crops only."""
    import onnx
    import onnxruntime as ort
    from meme_filter.onnx_utils import make_onnx_session_options

    probe = deepcopy(prefix)
    names = [probe.graph.input[0].name] + [node.output[0] for node in probe.graph.node]
    del probe.graph.output[:]
    for name in names:
        probe.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    session = ort.InferenceSession(probe.SerializeToString(), sess_options=make_onnx_session_options(2),
                                   providers=["CPUExecutionProvider"])
    limits = {name: (0., 0.) for name in names}
    for feed in samples:
        for name, values in zip(names, session.run(None, feed)):
            low, high = limits[name]
            limits[name] = min(low, float(values.min())), max(high, float(values.max()))
    return limits


def _quantize(prefix, samples):
    """Encode each convolution as two per-channel INT8 convolutions with UINT16 activations."""
    import onnx
    from onnx import helper, numpy_helper

    limits = _ranges(prefix, samples)
    graph = prefix.graph
    params = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes = []
    constants = []
    outputs = {}

    def constant(name, value):
        constants.append(numpy_helper.from_array(value, name))
        return name

    def convert(op, args, name, **attrs):
        nodes.append(helper.make_node(op, args, [name], name=name, domain="com.microsoft", **attrs))
        return name

    def activation(name, low, high):
        scale = np.array(max(high - low, 1e-6) / 65535, np.float32)
        zero = np.array(np.clip(round(-low / float(scale)), 0, 65535), np.uint16)
        args = [constant(name + "_scale", scale), constant(name + "_zero", zero)]
        quant = convert("QuantizeLinear", [name, *args], name + "_q")
        return convert("DequantizeLinear", [quant, *args], name + "_dq"), scale

    def calibrated(name):
        # Allow headroom for unseen lighting. A zero lower bound fuses the following ReLU.
        low, high = limits[name]
        return activation(name, low * 1.35, high * 1.35)

    def per_channel(name, value, scale):
        args = [constant(name + "_q", value), constant(name + "_scale", scale),
                constant(name + "_zero", np.zeros_like(scale, dtype=value.dtype))]
        return convert("DequantizeLinear", args, name + "_dq", axis=0)

    inp = graph.input[0].name
    outputs[inp] = calibrated(inp)
    relu = {n.input[0]: n.output[0] for n in graph.node if n.op_type == "Relu"}
    for node in graph.node:
        if node.op_type == "Relu":
            continue
        name = relu.get(node.output[0], node.output[0])
        if node.op_type == "Add":
            nodes.append(helper.make_node("Add", [outputs[k][0] for k in node.input], [name], name=node.name))
        elif node.op_type == "Conv":
            x, x_scale = outputs[node.input[0]]
            weight, bias = (params[k] for k in node.input[1:])
            low, high = limits[name]
            peak = max(abs(low), abs(high), 1e-5)
            parts = []
            for fine in (False, True):
                part = name + ("_fine" if fine else "_main")
                scale = np.maximum(np.max(abs(weight), axis=(1, 2, 3)) / 127, 1e-12 if fine else 1e-10)
                # Keep the bias representable in signed INT32 even for nearly zero channels.
                scale = np.maximum(scale, abs(bias) / (2e9 * x_scale))
                expanded = scale[:, None, None, None]
                quant = np.rint(weight / expanded).clip(-127, 127).astype(np.int8)
                bias_scale = x_scale * scale
                conv = deepcopy(node)
                conv.name = part
                conv.output[0] = part
                conv.input[:] = [x, per_channel(part + "_w", quant, scale),
                                 per_channel(part + "_b", np.rint(bias / bias_scale).astype(np.int32), bias_scale)]
                nodes.append(conv)
                # Add before rectification so the correction can have either sign.
                bounds = (-.06 * peak, .06 * peak) if fine else (min(low * 1.35, -.04 * peak), high * 1.35)
                parts.append(activation(part, *bounds)[0])
                weight = weight - quant * expanded
                bias = np.zeros_like(bias)
            nodes.append(helper.make_node("Add", parts, [name], name=name + "_sum"))
        else:
            raise ValueError(f"Unsupported Face Lens operation: {node.op_type}")
        outputs[name] = calibrated(name)

    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(constants)
    del graph.value_info[:]
    graph.output[0].name = outputs[BOUNDARY][0]
    onnx.checker.check_model(prefix)


def prepare(folded: Path, target: Path, samples):
    """Split the constant-folded tongue graph and cache both parts locally."""
    import onnx
    from onnx.utils import extract_model

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        front, tail = Path(tmp) / "front.onnx", Path(tmp) / "tail.onnx"
        extract_model(str(folded), str(front), [next(iter(samples[0]))], [BOUNDARY])
        extract_model(str(folded), str(tail), [BOUNDARY], ["tongue"])
        model = onnx.load(front)
        _quantize(model, samples)
        onnx.save(model, front)
        os.replace(tail, tail_path(target))
        os.replace(front, target)


def validation_feeds(feeds):
    """Exercise translated, rotated and partially obscured held-out crops."""
    import cv2

    cases = list(feeds)
    for angle in (-8, -4, 4, 8):
        for feed in feeds:
            (key, x), = feed.items()
            size = x.shape[-1]
            matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.)
            matrix[:, 2] += (angle / 2, -angle / 2)
            img = cv2.warpAffine(x[0].transpose(1, 2, 0), matrix, (size, size),
                                 borderMode=cv2.BORDER_REPLICATE)
            cases.append({key: np.ascontiguousarray(img.transpose(2, 0, 1)[None])})
            masked = x.copy()
            masked[:, :, 166:198 + angle * 2, 75:180] = 0
            cases.append({key: masked})
    return cases


def _score(logits):
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid Face Lens logits")
    from meme_filter.face_expression import _softmax
    return float(_softmax(logits[0])[1])


def check_thresholds(actual, reference):
    score, expected = _score(actual), _score(reference)
    if any((score >= cutoff) != (expected >= cutoff) for cutoff in (.82, .94)):
        raise ValueError("Tongue decision differs from CPU")


def needs_retry(logits):
    score = _score(logits)
    return np.linalg.norm(logits) < .12 or any(abs(score - cutoff) < .01 for cutoff in (.5, .82, .94))


class LensSession:
    """Run the FP32 head and any uncertain-crop retry inside the isolated worker."""

    def __init__(self, prefix, target, cpu):
        import onnxruntime as ort
        from meme_filter.onnx_utils import make_onnx_session_options

        self.prefix = prefix
        self.cpu = cpu
        self.tail = ort.InferenceSession(str(tail_path(target)), sess_options=make_onnx_session_options(1),
                                         providers=["CPUExecutionProvider"])
        self.retries = 0

    def run(self, outputs, feed):
        features, = self.prefix.run(None, feed)
        if not np.isfinite(features).all():
            raise ValueError("Invalid Face Lens features")
        logits, = self.tail.run(["tongue"], {BOUNDARY: features})
        if needs_retry(logits):
            self.retries += 1
            return self.cpu.run(["tongue"], feed)
        return [logits]
