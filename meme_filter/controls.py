"""Shared Web Booth and desktop actions."""

from meme_filter.app_state import ENGINES, MODES, RES_PRESETS
from meme_filter.i18n import tr
from meme_filter.renderer import ENGINE_LABELS, MODE_LABELS


def on_off(enabled: bool) -> str:
    return tr("ON") if enabled else tr("OFF")


class BoothControls:
    def __init__(self, state: dict, worker, set_toast, *, web: bool):
        self.web = web
        self.state = state
        self.worker = worker
        self.detector = worker.detector
        self.toast = set_toast

    def set_engine(self, engine: str | None = None):
        if engine is None:
            engine = ENGINES[(self.state["engine_idx"] + 1) % len(ENGINES)]
        self.state["engine_idx"] = ENGINES.index(engine)
        self.detector.detection_mode = engine
        self.toast(tr("Engine changed to {}", tr(ENGINE_LABELS[engine])))

    def set_mode(self, mode: str | None = None):
        if mode is None:
            mode = MODES[(self.state["mode_idx"] + 1) % len(MODES)]
        self.state["mode_idx"] = MODES.index(mode)
        label = tr(MODE_LABELS[mode])
        self.toast(tr("Layout: {}", label) if not self.web else tr("Layout changed to {}", label))

    def request_resolution(self, resolution: tuple[int, int] | None = None):
        if resolution is None:
            cur = self.state["cur_res"]
            index = (RES_PRESETS.index(cur) + 1) % len(RES_PRESETS) if cur in RES_PRESETS else 3
            resolution = RES_PRESETS[index]
        self.state["pending_res"] = resolution
        self.toast(tr("Changing resolution to {}×{}...", *resolution) if not self.web
                   else tr("Changing camera resolution to {}×{}...", *resolution))

    def clear_training(self, target: str, names: dict):
        with self.worker.det_lock:
            self.detector.personal.clear_class(target)
        name = names.get(target, target)
        self.toast(tr("Cleared samples for '{}'", name) if not self.web else tr("Cleared training samples for {}", name))

    def toggle_debug(self):
        self.state["debug"] = not self.state["debug"]
        value = on_off(self.state["debug"])
        self.toast(tr("Skeleton and telemetry: {}", value) if self.web else tr("Debug: {}", value))

    def toggle_face_expressions(self):
        enabled = not self.detector.face_expressions_enabled
        self.detector.face_expressions_enabled = enabled
        self.toast(tr("Facial expressions (EmotiEffLib + LibreFace AU): {}", on_off(enabled)) if self.web
                   else tr("Facial expressions: {}", on_off(enabled)))

    def toggle_guide(self):
        self.state["guide"] = not self.state["guide"]

    def request_snapshot(self):
        self.state["save_requested"] = True
