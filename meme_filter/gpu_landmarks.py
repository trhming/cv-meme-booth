"""Landmark pipeline for the fixed MediaPipe Tasks exported by convert_landmarks.

Coordinates and tracking rectangles are in pixels of the resized RGB frame.
Only the final projection divides x/y by the frame dimensions.
"""
from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

# Input order of MediaPipe's 146-point blendshape model (Apache-2.0).
# https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc
BLEND_POINTS = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58,
    61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109,
    127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158,
    159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
    249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297,
    300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361,
    362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389,
    390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474,
    475, 476, 477,
]


def rows(array):
    return list(map(tuple, array.tolist()))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


@lru_cache(maxsize=3)
def anchors(size):
    levels = [(8, 2), (16, 2), (32, 6)] if size == 224 else [(8, 2), (16, 6)]
    return np.array([((x + .5) * stride, (y + .5) * stride)
                     for stride, repeat in levels for y in range(size // stride)
                     for x in range(size // stride) for _ in range(repeat)], np.float32)


def weighted_boxes(raw, size, threshold, overlap, limit):
    grid = anchors(size)
    offsets = raw[:-len(grid)].reshape(len(grid), -1)
    scores = sigmoid(raw[-len(grid):])
    ids = np.flatnonzero(scores >= threshold)
    ids = ids[np.argsort(-scores[ids])]
    coords = offsets[ids].reshape(len(ids), offsets.shape[1] // 2, 2).copy()
    coords[:, 0] += grid[ids]
    coords[:, 2:] += grid[ids, None]
    lo, hi = coords[:, 0] - .5 * coords[:, 1], coords[:, 0] + .5 * coords[:, 1]
    area = coords[:, 1].prod(axis=1)
    remaining = np.arange(len(ids))
    for _ in range(limit):
        if not remaining.size:
            break
        best = remaining[0]
        delta = np.minimum(hi[best], hi[remaining]) - np.maximum(lo[best], lo[remaining])
        inter = np.maximum(delta, 0).prod(axis=1)
        match = inter > overlap * (area[best] + area[remaining] - inter)
        match[0] = True
        group = remaining[match]
        yield np.average(coords[group], axis=0, weights=scores[ids[group]])
        remaining = remaining[~match]


def angle(vector):
    return math.atan2(float(vector[1]), float(vector[0]))


@dataclass
class Region:
    center: np.ndarray
    side: float
    rotation: float = 0.0

    @property
    def axes(self):
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        return np.array([[c, -s], [s, c]], dtype=np.float32)

    def crop(self, image, size, *, detector=False, signed=False, buffers=None):
        matrix = self.axes * (self.side / size)
        affine = np.column_stack((matrix, self.center - matrix.sum(axis=1) * (size / 2)))
        if buffers is None:
            pixels, tensor = None, None
        else:
            if size not in buffers:
                shape = (size, size, 3)
                buffers[size] = np.empty(shape, np.uint8), np.empty(shape, np.float32)
            pixels, tensor = buffers[size]
        pixels = cv2.warpAffine(image, affine, (size, size), dst=pixels, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT if detector else cv2.BORDER_REPLICATE)
        tensor = np.multiply(pixels, np.float32((2 if signed else 1) / 255), out=tensor)
        if signed:
            tensor -= 1
        return tensor[None]

    def project(self, points, size):
        return (points / size - .5) @ self.axes.T * self.side + self.center

    def overlaps(self, other):
        half = (self.side + other.side) / 2
        intersection = np.clip(half - np.abs(self.center - other.center), 0,
                               min(self.side, other.side)).prod()
        return intersection > (self.side**2 + other.side**2 - intersection) * .5


def pose_region(center, top):
    delta = top - center
    return Region(center, 2.5 * float(np.linalg.norm(delta)), angle(delta) + math.pi / 2)


def same_palm(first, second, frame_shape):
    """Compare wrist and knuckles in pixels, independent of fingertip pose and hand label."""
    points = np.asarray([first, second], dtype=np.float32)[:, [0, 5, 9, 13, 17], :2]
    points *= (frame_shape[1], frame_shape[0])
    span = np.linalg.norm(np.ptp(points, axis=1), axis=1).min()
    distances = np.linalg.norm(points[0] - points[1], axis=1)
    # Require agreement across the palm so crossing wrists alone never merge hands.
    return np.count_nonzero(distances <= .30 * span) >= 4


def next_hand(points):
    # Use the wrist and proximal joints so extended fingertips do not move the crop.
    palm = points[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]]
    direction = (points[5] + 2 * points[9] + points[13]) / 4 - points[0]
    region = Region(points[0], 0, angle(direction) + math.pi / 2)
    rotated = palm @ region.axes
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    region.side = 2 * float(max(high - low))
    center = (low + high) / 2
    center[1] -= .1 * (high[1] - low[1])
    region.center = region.axes @ center
    return region


class FaceRotation:
    """Fit the weighted canonical face to projected points for yaw/pitch/roll."""

    def __init__(self, task):
        from mediapipe.tasks.cc.vision.face_geometry.proto import geometry_pipeline_metadata_pb2

        with zipfile.ZipFile(task) as archive:
            data = archive.read("geometry_pipeline_metadata_landmarks.binarypb")
        meta = geometry_pipeline_metadata_pb2.GeometryPipelineMetadata.FromString(data)
        basis = meta.procrustes_landmark_basis
        self.ids = [b.landmark_id for b in basis]
        weights = np.array([b.weight for b in basis])[:, None]
        ref = np.asarray(meta.canonical_mesh.vertex_buffer).reshape(-1, 5)[self.ids, :3]
        ref -= (weights * ref).sum(axis=0) / weights.sum()
        self.design = (ref * weights).T
        self.energy = (self.design * ref.T).sum()

    def __call__(self, points, w, h):
        screen = (points[self.ids] - [w/2, h/2, 0]) * [1, -1, -1] / (h * math.sqrt(.75))
        depth = 1 - screen[:, 2] + points[:468, 2].mean() / (h * math.sqrt(.75))
        runtime = screen
        scale = 1.0
        for step in range(3):
            u, singular, vt = np.linalg.svd(runtime.T @ self.design.T)
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
                singular[-1] *= -1
            if step < 2:
                scale *= max(singular.sum() / self.energy, 1e-6)
                z = depth / scale
                runtime = np.column_stack((screen[:, :2] * z[:, None], -z))
        matrix = np.eye(4)
        matrix[:3, :3] = u @ vt
        return matrix


POSE_FULL_SIZE = 196 + 39 * 64 * 64 + 117
POSE_COMPACT_SIZE = 196 + 117
_POSE_OFFSETS = np.arange(-3, 4)
_POSE_CHANNELS = np.arange(39)[:, None, None]


def refine_pose(points, heatmap):
    # Refine the 39 regressions inside a local 7x7 heatmap window.
    offsets = _POSE_OFFSETS
    x, y = (points[:, :2] / 4).astype(np.int32).T
    xx = x[:, None, None] + offsets[None, None, :]
    yy = y[:, None, None] + offsets[None, :, None]
    values = heatmap[_POSE_CHANNELS, yy.clip(0, 63), xx.clip(0, 63)]
    weights = sigmoid(values) * ((xx >= 0) & (xx < 64) & (yy >= 0) & (yy < 64))
    valid = (weights.max(axis=(1, 2)) >= .5) & (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
    total = weights[valid].sum(axis=(1, 2))
    for axis, coords in enumerate((xx, yy)):
        points[valid, axis] = 4 * (weights * coords).sum(axis=(1, 2))[valid] / total


def compact_pose(raw):
    """Refine once before IPC. Preserve presence, depth and world coordinates for CPU guards."""
    if raw.shape != (POSE_FULL_SIZE,):
        raise ValueError("Invalid raw pose output")
    result = np.concatenate((raw[:196], raw[-117:]))
    if raw[195] >= .5:
        refine_pose(result[:195].reshape(39, 5), raw[196:-117].reshape(39, 64, 64))
    return result


class LandmarkPipeline:
    """One tracker per GPU worker. Discard tracking on mode/stream changes."""

    def __init__(self, worker, models, groups=("face", "hand", "pose")):
        from mediapipe.tasks.python.vision.face_landmarker import Blendshapes

        self.worker = worker
        self.groups = groups
        # Runs are synchronous. Each tracker owns its buffers through any CPU retry.
        self._crop_buffers = {}
        self.rotation = FaceRotation(models / "face_landmarker.task") if "face" in groups else None
        self.names = ["_neutral" if not b.value else b.name.split("_")[0].lower() +
                      "".join(word.title() for word in b.name.split("_")[1:]) for b in Blendshapes]
        self.tracks = {}
        self.history = {}
        self.last = None

    def run(self, name, tensor):
        return self.worker.run(name + ".onnx", None, {"input": tensor})[0]

    def regions(self, rgb, kind, limit):
        h, w = rgb.shape[:2]
        frame = Region(np.array([w / 2, h / 2], np.float32), max(h, w))
        size = {"face": 128, "hand": 192, "pose": 224}[kind]
        tensor = frame.crop(rgb, size, detector=True, signed=kind != "hand", buffers=self._crop_buffers)
        raw = self.run(kind + "_detector", tensor)
        threshold, overlap = (.58, .3) if kind == "hand" else (.5, .5)
        for box in weighted_boxes(raw, size, threshold, overlap, limit):
            center = frame.project(box[0], size)
            side = float(max(box[1])) * frame.side / size
            key = frame.project(box[2:], size)
            if kind == "pose":
                roi = pose_region(key[0], key[1])
            elif kind == "hand":
                # The pinned Tasks graph sets rotation_vector_target_angle (radians)
                # to 90.0, unlike the degrees field used by pose detection.
                roi = Region(center, 2.6 * side, angle(key[2] - key[0]) + 90.0)
                roi.center -= .5 * side * roi.axes[:, 1]
            else:
                roi = Region(center, 1.5 * side, angle(key[1] - key[0]))
            if roi.side > 1:
                yield roi

    def smooth(self, kind, points, side):
        if not self.single_video:
            return points
        previous = self.history.get(kind)
        velocity = np.zeros_like(points)
        filtered = points
        if previous is not None:
            raw, last, speed = previous
            rate = 1 / self.dt
            derivative = (points - raw) * rate / max(side, .001)
            velocity = speed + (derivative - speed) / (1 + rate / math.tau)
            cutoff = .05 + 80 * np.abs(velocity)
            filtered = last + (points - last) / (1 + rate / (math.tau * cutoff))
        self.history[kind] = points, filtered, velocity
        return filtered

    def predict(self, rgb, kind, roi):
        h, w = rgb.shape[:2]
        size = 224 if kind == "hand" else 256
        raw = self.run(kind + "_landmarks_detector", roi.crop(rgb, size, buffers=self._crop_buffers))
        if kind == "pose":
            if raw[195] < .5:
                return None
            points = raw[:195].reshape(39, 5)
            if raw.shape != (POSE_COMPACT_SIZE,):
                refine_pose(points, raw[196:-117].reshape(39, 64, 64))
            xy = roi.project(points[:, :2], size)
            region = pose_region(xy[33], xy[34])
            xy = self.smooth(kind, xy[:33], region.side)
            world = raw[-117:].reshape(39, 3)[:33]
            world[:, :2] = world[:, :2] @ roi.axes.T
            vis = sigmoid(points[:33, 3])
            return region, (rows(np.column_stack((xy / [w, h], vis))), rows(np.column_stack((world, vis))))
        if kind == "hand":
            if raw[63] < .55:
                return None
            points = raw[:63].reshape(21, 3)
            xy = roi.project(points[:, :2], size)
            points[:, :2] = xy / [w, h]
            points[:, 2] *= roi.side / (size * w * .4)
            return next_hand(xy), (rows(points), "Right" if raw[64] > .5 else "Left")
        if raw[-1] < 0:
            return None
        points = raw[:-1].reshape(478, 3)
        xy = roi.project(points[:, :2], size)
        points[:, :2] = xy
        points[:, 2] *= roi.side / size
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        region = Region((lo + hi) / 2, 1.5 * float(max(hi - lo)), angle(xy[263] - xy[33]))
        points = self.smooth(kind, points, region.side)
        blend = self.run("face_blendshapes", points[BLEND_POINTS, :2][None])
        return region, (rows(points / [w, h, w]), dict(zip(self.names, blend.tolist())), self.rotation(points, w, h))

    def detect(self, rgb, count, timestamp, groups=None):
        if groups is None:
            groups = self.groups
        stream = (rgb.shape, count)
        if (timestamp is None or self.last is None or self.stream != stream
                or not 0 < timestamp - self.last < .5):
            self.tracks.clear()
            self.history.clear()
        self.single_video = timestamp is not None and count == 1
        self.dt = max(.001, timestamp - self.last) if self.single_video and self.last is not None else 1 / 30
        self.last, self.stream = timestamp, stream
        results = []
        for kind in ("face", "hand", "pose"):
            if kind not in groups:
                results.append(None)
                self.history.pop(kind, None)
                self.tracks.pop(kind, None)
                continue
            items, regions = [], []
            limit = count * (2 if kind == "hand" else 1)
            def try_region(roi):
                prediction = self.predict(rgb, kind, roi)
                if prediction is not None:
                    region, item = prediction
                    # Different crops can converge on one hand. Drop the duplicate
                    # before it fills the last slot and prevents palm reacquisition.
                    if kind == "hand" and any(same_palm(item[0], prev[0], rgb.shape) for prev in items):
                        return
                    if 1 < region.side < 10 * max(rgb.shape):
                        regions.append(region)
                    items.append(item)

            # Reacquire lost tracks on this frame. A failed crop must not
            # suppress a fresh detection or leave a gap in motion signals.
            for roi in self.tracks.get(kind, []):
                try_region(roi)
            if len(items) < limit:
                tracked = regions.copy()
                for roi in self.regions(rgb, kind, limit):
                    if not any(roi.overlaps(prev) for prev in tracked):
                        try_region(roi)
                    if len(items) == limit:
                        break
            if not items:
                self.history.pop(kind, None)
            self.tracks[kind] = regions
            results.append(items)
        return results
