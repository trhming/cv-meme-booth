#!/usr/bin/env python3
"""Download V3 Pro ML models:
- MediaPipe: FaceLandmarker, HandLandmarker (21 landmarks -> HaGRIDv2 ONNX), PoseLandmarker Full
- Object: YOLO11n ONNX (held cup & cell phone)
- Option 1 (Facial Emotion + Valence/Arousal + 1280-dim Embedding): EmotiEffLib enet_b0_8_va_mtl.onnx
- Option 2 (FACS Action Unit Presence + Intensity): LibreFace 2.0 ONNX (extracted from official NuGet)
- Option 3 (Tongue-Out Detection, mouth-gated): face-lens student.onnx (CC BY 4.0, snakajima/face-lens)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Direct single-file downloads (primary + fallbacks)
MODELS: dict[str, list[str]] = {
    "face_landmarker.task": [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ],
    "hand_landmarker.task": [
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ],
    "pose_landmarker_full.task": [
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    ],
    "yolo11n.onnx": [
        "https://huggingface.co/booknerd/yolov11/resolve/main/yolo11n.onnx",
        "https://raw.githubusercontent.com/espressif/esp-dl/master/models/coco_detect/models/yolo11n.onnx",
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
    ],
    "enet_b0_8_va_mtl.onnx": [
        "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
        "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
    ],
    "face_lens_student.onnx": [
        "https://huggingface.co/snakajima/face-lens/resolve/main/student.onnx",
        "https://huggingface.co/snakajima/face-lens/resolve/v1/student.onnx",
    ],
}

# LibreFace 2.0 official ONNX AU models bundled in NuGet package (.nupkg is a standard ZIP)
LIBREFACE_NUPKG_URLS = [
    "https://api.nuget.org/v3-flatcontainer/libreface/2.0.0/libreface.2.0.0.nupkg",
]
LIBREFACE_TARGETS: dict[str, str] = {
    "contentFiles/any/any/LibreFace_AU_Encoder.onnx": "libreface_au_encoder.onnx",
    "contentFiles/any/any/LibreFace_AU_Intensity.onnx": "libreface_au_intensity.onnx",
    "contentFiles/any/any/LibreFace_AU_Presence.onnx": "libreface_au_presence.onnx",
}


def download_one(filename: str, urls: list[str], min_bytes: int = 500_000):
    dst = MODELS_DIR / filename
    if dst.exists() and dst.stat().st_size > min_bytes:
        print(f"Cached   {filename} ({dst.stat().st_size / 1e6:.2f} MB)")
        return

    last_err = None
    for url in urls:
        print(f"Fetching {filename} from {url} ...")
        try:
            r = requests.get(url, timeout=120, stream=True, allow_redirects=True)
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size < min_bytes:
                tmp.unlink(missing_ok=True)
                raise ValueError("Downloaded file too small, trying fallback...")
            tmp.replace(dst)
            print(f"  OK -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
            return
        except Exception as e:
            last_err = e
            print(f"  [warn] failed: {e}")

    raise RuntimeError(f"Failed to download {filename}: {last_err}")


def download_libreface_au_models():
    missing = [
        (zip_member, out_name)
        for zip_member, out_name in LIBREFACE_TARGETS.items()
        if not (MODELS_DIR / out_name).exists() or (MODELS_DIR / out_name).stat().st_size < 100_000
    ]
    if not missing:
        for out_name in LIBREFACE_TARGETS.values():
            p = MODELS_DIR / out_name
            print(f"Cached   {out_name} ({p.stat().st_size / 1e6:.2f} MB)")
        return

    tmp_zip = MODELS_DIR / "_libreface_2.0.0.nupkg.part"
    last_err = None
    for url in LIBREFACE_NUPKG_URLS:
        print(f"Fetching LibreFace 2.0 ONNX bundle from {url} ...")
        try:
            r = requests.get(url, timeout=180, stream=True, allow_redirects=True)
            r.raise_for_status()
            with tmp_zip.open("wb") as f:
                for chunk in r.iter_content(chunk_size=131072):
                    if chunk:
                        f.write(chunk)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for zip_member, out_name in LIBREFACE_TARGETS.items():
                    dst = MODELS_DIR / out_name
                    tmp_out = dst.with_suffix(".onnx.part")
                    with zf.open(zip_member) as src, tmp_out.open("wb") as out_f:
                        while True:
                            buf = src.read(131072)
                            if not buf:
                                break
                            out_f.write(buf)
                    tmp_out.replace(dst)
                    print(f"  Extracted -> {out_name} ({dst.stat().st_size / 1e6:.2f} MB)")
            tmp_zip.unlink(missing_ok=True)
            return
        except Exception as e:
            last_err = e
            tmp_zip.unlink(missing_ok=True)
            print(f"  [warn] failed: {e}")

    raise RuntimeError(f"Failed to download LibreFace 2.0 ONNX bundle: {last_err}")


def main():
    for filename, urls in MODELS.items():
        download_one(filename, urls)
    download_libreface_au_models()


if __name__ == "__main__":
    main()
