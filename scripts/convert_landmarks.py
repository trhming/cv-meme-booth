"""Export the bundled MediaPipe Tasks networks for the optional DirectML worker.

This is a fixed-shape exporter for the operators and tensor layouts in these
specific bundles. No TensorFlow install or additional model download is needed.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.prefix) / "gpu-convert"))
import onnx
import tflite as tf
from onnx import helper as h, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OPS = {v: k for k, v in vars(tf.BuiltinOperator).items() if isinstance(v, int)}
# Skip segmentation masks and unused outputs. Concatenate in this order for IPC.
OUTPUTS = {
    "pose_detector": (0, 1), "pose_landmarks_detector": (0, 1, 3, 4),
    "hand_detector": (0, 1), "hand_landmarks_detector": (0, 1, 2),
    "face_detector": (0, 1), "face_landmarks_detector": (0, 1),
    "face_blendshapes": (0,),
}


def options(op, cls):
    table = op.BuiltinOptions()
    obj = cls()
    obj.Init(table.Bytes, table.Pos)
    return obj


def vector(table, kind):
    vec = {1: tf.Int32Vector, 2: tf.Uint16Vector, 3: tf.Uint8Vector}[kind]()
    vec.Init(table.Bytes, table.Pos)
    return vec.ValuesAsNumpy().astype(np.int32)


def constant(model, tensor):
    data = model.Buffers(tensor.Buffer()).DataAsNumpy()
    dtype = {tf.TensorType.FLOAT16: np.float16, tf.TensorType.INT32: np.int32}[tensor.Type()]
    array = np.frombuffer(data, dtype)
    shape = tuple(tensor.ShapeAsNumpy()) if tensor.ShapeLength() else ()
    if tensor.Sparsity():
        # Pose detection uses CSR compression on the last axis of 1x1 kernels.
        sparse = tensor.Sparsity()
        if list(sparse.TraversalOrderAsNumpy()) != [0, 1, 2, 3] or shape[1:3] != (1, 1):
            raise ValueError("Unsupported sparse kernel layout")
        dim = sparse.DimMetadata(3)
        offsets = vector(dim.ArraySegments(), dim.ArraySegmentsType())
        cols = vector(dim.ArrayIndices(), dim.ArrayIndicesType())
        dense = np.zeros(shape, dtype)
        dense[np.repeat(np.arange(shape[0]), np.diff(offsets)), 0, 0, cols] = array
        return dense
    return array.reshape(shape)


def convert(name, data):
    model = tf.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    # Image networks stay NCHW until the detection heads. The mixer explicitly
    # permutes feature axes and uses NHWC between its pointwise convolutions.
    mixer = name == "face_blendshapes"
    nodes, weights, values, tensors = [], [], {}, {}

    def shape(i):
        t = graph.Tensors(i)
        return [t.Shape(j) for j in range(t.ShapeLength())]

    def weight(a):
        key = f"c{len(weights)}"
        weights.append(numpy_helper.from_array(np.asarray(a), key))
        return key

    def emit(kind, *inputs, **attrs):
        key = f"v{len(nodes)}"
        nodes.append(h.make_node(kind, list(inputs), [key], **attrs))
        return key

    def nhwc(key):
        return emit("Transpose", key, perm=[0, 2, 3, 1])

    def nchw(key):
        return emit("Transpose", key, perm=[0, 3, 1, 2])

    def ref(i):
        if i not in tensors:
            tensors[i] = weight(values[i])
        return tensors[i]

    def activation(key, mode):
        if mode == tf.ActivationFunctionType.RELU6:
            return emit("Clip", key, weight(np.float32(0)), weight(np.float32(6)))
        if mode == tf.ActivationFunctionType.RELU:
            return emit("Relu", key)
        if mode:
            raise ValueError(f"Unknown activation {mode}")
        return key

    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        if model.Buffers(t.Buffer()).DataLength():
            values[i] = constant(model, t)
    inp = graph.Inputs(0)
    tensors[inp] = "input" if mixer else nchw("input")
    for j in range(graph.OperatorsLength()):
        op = graph.Operators(j)
        kind = OPS[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
        ids = list(map(int, op.InputsAsNumpy()))
        a, out = ids[0], op.Outputs(0)
        if kind in ("DENSIFY", "DEQUANTIZE"):
            values[out] = values[a].astype(np.float32)
            continue
        x = ref(a)
        dims = shape(out)
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D", "MAX_POOL_2D"):
            cfg = options(op, {"CONV_2D": tf.Conv2DOptions, "DEPTHWISE_CONV_2D": tf.DepthwiseConv2DOptions,
                               "MAX_POOL_2D": tf.Pool2DOptions}[kind])
            strides = [cfg.StrideH(), cfg.StrideW()]
            pool = kind == "MAX_POOL_2D"
            kernel = [cfg.FilterHeight(), cfg.FilterWidth()] if pool else shape(ids[1])[1:3]
            pads = [0] * 4
            if cfg.Padding() == tf.Padding.SAME:
                for axis in range(2):
                    total = max(0, (dims[axis+1]-1)*strides[axis]+kernel[axis]-shape(a)[axis+1])
                    pads[axis], pads[axis+2] = total // 2, total - total // 2
            if pool:
                y = emit("MaxPool", x, strides=strides, pads=pads, kernel_shape=kernel)
            else:
                depth = kind == "DEPTHWISE_CONV_2D"
                w = values[ids[1]].transpose((3, 0, 1, 2) if depth else (0, 3, 1, 2))
                y = emit("Conv", nchw(x) if mixer else x, weight(w), ref(ids[2]),
                         strides=strides, pads=pads, group=shape(a)[3] if depth else 1)
                if mixer:
                    y = nhwc(y)
            y = activation(y, cfg.FusedActivationFunction())
        elif kind == "PAD":
            pads = values[ids[1]][[0, 3, 1, 2]].T.flatten().astype(np.int64)
            y = emit("Pad", x, weight(pads))
        elif kind == "PRELU":
            y = emit("PRelu", x, weight(values[ids[1]].reshape(-1, 1, 1)))
        elif kind == "RESIZE_BILINEAR":
            scales = [1, 1, dims[1]/shape(a)[1], dims[2]/shape(a)[2]]
            y = emit("Resize", x, weight(np.array([], np.float32)), weight(np.array(scales, np.float32)), mode="linear",
                     coordinate_transformation_mode="half_pixel")
        elif kind == "DEPTH_TO_SPACE":
            y = emit("DepthToSpace", x, blocksize=options(op, tf.DepthToSpaceOptions).BlockSize())
        elif kind == "FULLY_CONNECTED":
            y = emit("Gemm", x, ref(ids[1]), ref(ids[2]), transB=1)
        elif kind == "CONCATENATION":
            y = emit("Concat", *map(ref, ids), axis=options(op, tf.ConcatenationOptions).Axis())
        elif kind in ("MEAN", "SUM"):
            axes = values[ids[1]].reshape(-1).tolist() if mixer else [2, 3]
            y = emit("ReduceMean" if kind == "MEAN" else "ReduceSum", x,
                     axes=axes, keepdims=int(len(dims) == len(shape(a))))
        elif kind == "TRANSPOSE":
            y = emit("Transpose", x, perm=values[ids[1]].tolist())
        elif kind == "STRIDED_SLICE" and np.prod(shape(a)) != np.prod(dims):
            y = emit("Slice", x, weight(np.zeros(len(dims), np.int64)), weight(np.array(dims, np.int64)))
        elif kind in ("RESHAPE", "STRIDED_SLICE"):
            y = emit("Reshape", nhwc(x) if not mixer and len(shape(a)) == 4 else x,
                     weight(np.array(dims, np.int64)))
        elif kind == "SQUARED_DIFFERENCE":
            diff = emit("Sub", x, ref(ids[1]))
            y = emit("Mul", diff, diff)
        elif kind == "RSQRT":
            y = emit("Reciprocal", emit("Sqrt", x))
        else:
            op_name = {"RELU": "Relu", "LOGISTIC": "Sigmoid", "MUL": "Mul", "ADD": "Add",
                       "SUB": "Sub", "DIV": "Div", "NEG": "Neg", "SQRT": "Sqrt"}[kind]
            y = emit(op_name, *map(ref, ids))
            if kind == "ADD":
                y = activation(y, options(op, tf.AddOptions).FusedActivationFunction())
        tensors[out] = y

    outputs = [graph.Outputs(i) for i in OUTPUTS[name]]
    flat = [emit("Reshape", ref(i), weight(np.array([-1], np.int64))) for i in outputs]
    nodes.append(h.make_node("Concat", flat, ["output"], axis=0))
    size = sum(int(np.prod(shape(i))) for i in outputs)
    graph_def = h.make_graph(nodes, name, [h.make_tensor_value_info("input", 1, shape(inp))],
                             [h.make_tensor_value_info("output", 1, [size])], weights)
    result = h.make_model(graph_def, opset_imports=[h.make_opsetid("", 12)])
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(exist_ok=True, parents=True)
    tasks = ("pose_landmarker_full", "hand_landmarker", "face_landmarker")
    if "--hand-only" in sys.argv:
        tasks = ("hand_landmarker",)
    elif "--pose-only" in sys.argv:
        tasks = ("pose_landmarker_full",)
    for task in tasks:
        with zipfile.ZipFile(ROOT / "models" / f"{task}.task") as bundle:
            for name in OUTPUTS:
                if task.startswith(name.split("_")[0]):
                    print(f"[setup] Exporting {name}...")
                    result = convert(name, bundle.read(name + ".tflite"))
                    onnx.save(result, target / f"{name}.onnx")
