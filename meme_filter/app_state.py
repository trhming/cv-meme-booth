"""Initial booth state and localized pack lookup tables."""

from meme_filter.capture import AutoCapture
from meme_filter.i18n import tr
from meme_filter.personal_model import NEUTRAL_CLASS

MODES = ["split", "overlay", "takeover"]
ENGINES = ["hybrid", "personal", "auto"]
RES_PRESETS: list[tuple[int, int]] = [
    (640, 360),
    (640, 480),
    (960, 540),
    (1280, 720),
    (1920, 1080),
]


def pack_context(catalog: list[dict]) -> dict:
    ids = [m["id"] for m in catalog]
    return {
        "meme_ids": ids,
        "train_targets": [NEUTRAL_CLASS, *ids],
        "name_map": {NEUTRAL_CLASS: tr("NEUTRAL (Resting)")} | {m["id"]: m["name"] for m in catalog},
    }


def initial_state(args, resolution, local_cams_cache: list[dict]) -> dict:
    init_cam_index = None if args.camera_url else args.camera
    init_source_id = f"url:{args.camera_url}" if args.camera_url else f"local:{args.camera}"
    init_source_label = "IP Camera" if args.camera_url else f"Cam {args.camera}"
    init_is_android_usb = False
    for c in local_cams_cache:
        if c["id"] == init_source_id:
            if "android usb" in c.get("name", "").lower():
                init_is_android_usb = True
                init_source_label = "Android USB"
            else:
                init_source_label = f"Cam {c['index']}"
            break

    return {
        "mode_idx": MODES.index(args.mode),
        "engine_idx": ENGINES.index(args.engine),
        "debug": args.debug,
        "guide": False,
        "manual_idx": -1,
        "train_mode": False,
        "train_idx": 1,
        "toast": "",
        "toast_until": 0.0,
        "save_requested": False,
        "auto_capture": False,
        "auto_capture_delay": AutoCapture.DEFAULT_DELAY,
        "countdown": None,
        "photo_saved": None,
        "photo_notice_until": 0.0,
        "job": None,
        "cur_res": resolution,
        "local_res": resolution,
        "pending_res": None,
        "source_id": init_source_id,
        "source_label": init_source_label,
        "local_index": init_cam_index,
        "is_android_usb": init_is_android_usb,
        "mirror_override": None,
        "rotation": int(args.rotate),
        "flip_v": bool(args.flip_v),
        "last_url": args.camera_url,
        "pending_source": None,
        "local_cameras": local_cams_cache,
        "last_active_meme_id": None,
        "last_active_meme_name": "",
        "last_reason": "",
        "two_people": bool(args.two_people),
        "cv_fps_limit": args.cv_fps,
        "latest_strip_url": "",
        "latest_strip_name": "",
    }
