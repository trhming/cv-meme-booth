# Meme Pack Specification (Pack Spec v2)

Meme Booth auto-discovers every pack folder under `packs/` containing a valid `manifest.json`. Adding a new pack requires **no edits** to Python, JavaScript, HTML, or translation files outside your pack directory.

Two authoring modes are supported:

1. **Pure JSON (recommended):** Map each meme to built-in triggers from the canonical library (`meme_filter/pack_engine/triggers.py`). No Python code needed.
2. **Hybrid (`rules.py` plugin):** Add an optional `packs/<pack_id>/rules.py` to implement custom CV logic or wrap the built-in declarative classifier.

## 1. Directory Layout

```text
packs/<pack_id>/
├── manifest.json       # Required: metadata, ordering, aliases, i18n, SFX, YOLO objects, triggers
├── assets/             # Required: meme & optional idle media (.jpg/.png/.gif/.webp/.mp4/.webm)
├── sfx/                # Optional: custom audio overrides (<meme_id>.mp3|wav|ogg)
└── rules.py            # Optional: custom Python rule plugin (only when triggers are not enough)
```

- `<pack_id>` must match `^[a-z0-9][a-z0-9_]*$` and equal `manifest.json`'s `id`.
- Personal calibration and few-shot training data are stored automatically at `profiles/<pack_id>_profile.json`.
- Asset paths may be either pack-relative (`"assets/cat.jpg"`) or repo-relative (`"packs/<pack_id>/assets/cat.jpg"`). Path traversal (`..`) is rejected by the validator.

## 2. `manifest.json` Schema

### Pack-level fields

| Field | Required | Type | Description |
| --- | --- | --- | --- |
| `schema_version` | Recommended | `int` | Set to `2`. |
| `id` | Yes | `string` | Unique pack ID matching the folder name. |
| `order` | No | `int` | Sort order in pack selector and `K` cycle (default: `100`). |
| `aliases` | No | `string[]` | Alternative CLI/API names normalized to `id` (must be unique across packs). |
| `name` / `name_vi` | Yes / No | `string` | Display name (English default + optional inline Vietnamese override). |
| `short_name` | Yes | `string` | Compact label for the toolbar dropdown (e.g. `"Cat · 12"`). |
| `brand_name` | No | `string` | Header brand stamp (default: `"Meme Booth"`). |
| `description` / `description_vi` | Yes / No | `string` | One-line summary shown in the Guide overlay. |
| `uses_phone` | No | `bool` | Automatically set `true` if `"phone"` is in `yolo_objects` or any trigger uses `holding_phone`. |
| `yolo_objects` | No | `string[]` | COCO object names/groups to detect in one YOLO11n pass (e.g. `["cup", "phone", "banana", "cat"]`). Auto-extended from `holding_*` triggers. |
| `idle_message_en` / `idle_message_vi` | No | `string` | Idle status text shown while waiting for a pose. |
| `idle` | No | `object \| null` | Optional idle card (`id`, `name`, `category`, `pose_en`, `pose_vi`, `file`, optional `width`/`height`). |
| `memes` | Yes | `object[]` | Non-empty list of meme definitions. |

### Meme-level fields

| Field | Required | Type | Description |
| --- | --- | --- | --- |
| `id` | Yes | `string` | Unique meme ID within the pack. |
| `name` / `name_vi` | Yes / No | `string` | Display title (inline `*_vi` avoids editing `meme_filter/vi.json`). |
| `category` / `category_vi` | Yes / No | `string` | Filter category key (English kept stable in `category_id`). |
| `rank` / `rank_vi` | No | `string` | Badge subtitle (e.g. `"Viral Reaction"`). |
| `pose_en` / `pose_vi` | Yes | `string` | How-to-trigger instructions in English and Vietnamese. |
| `file` | Yes | `string` | Media path under `packs/<pack_id>/assets/`. |
| `kind` | No | `string` | `"face"`, `"hand"`, `"body"`, or `"object"`. Controls personal 512-dim AU embedding matching and Guide coloring (auto-inferred if omitted). |
| `sfx_profile` | No | `string` | Default Web Audio synth sound: `"boom"`, `"shock"`, `"ding"`, `"shush"`, `"bruh"`, `"pop"`, or `"six_seven"` (default: `"pop"`). |
| `sfx_loop` | No | `bool` | Loop custom SFX continuously while this meme stays active and stop when returning to idle (default: `false`). |
| `debug_label` | No | `string` | Badge text for Debug telemetry/overlay on hand/body/object memes. |
| `triggers` | Yes if no `rules.py` | `(string \| object)[]` | Trigger references from the canonical library below. |
| `width` / `height` | No | `int` | Optional media dimensions used for browser cache-busting query strings (`?v=WxH`). |

### Trigger entry syntax

Each item in `triggers` is either a trigger ID string or an object with optional overrides:

```json
"triggers": [
  "thumbs_up",
  {
    "id": "holding_object",
    "params": { "object": "banana", "min_score": 0.45 },
    "priority": 10,
    "debug_label": "holding_banana"
  }
]
```

## 3. Built-in Trigger Library

Triggers are evaluated in strict priority tier order (`Tier 1` → `Tier 6`). When any trigger in a tier matches, candidates in that tier are ranked by `(priority, score)` descending.

### Tier 1 — Held YOLO Objects (`object`)
| Trigger ID | Params | Default Debug Label | Description |
| --- | --- | --- | --- |
| `holding_cup` | `min_score` | `holding_cup` | Held cup or wine glass (COCO 40, 41). |
| `holding_phone` | `min_score` | `holding_phone` | Held cell phone (COCO 67). |
| `holding_object` | `object` (required), `min_score` | — | Any held COCO 80-class object (e.g. `banana`, `bottle`, `cat`, `dog`, `book`, `pizza`). |

### Tier 2 — Urgent Motion & Priority Hand (`hand`)
| Trigger ID | Params | Default Debug Label | Description |
| --- | --- | --- | --- |
| `six_seven_motion` | `min_score` | `six_seven` | Alternating up/down two-hand 6-7 motion. |
| `middle_finger_up` | `max_palm_y` | `middle_finger` | Middle finger raised (1 or 2 hands). |

### Tier 3 — Two-Hand & Upper-Body Poses (`hand` / `body`)
| Trigger ID | Params | Default Debug Label | Description |
| --- | --- | --- | --- |
| `hands_on_head` | — | `hands_on_head` | Both hands on the sides of the head. |
| `wakanda_xsign` | — | `xsign` | Arms or hands crossed into an X over chest. |
| `absolute_cinema` | `block_near_head` | `hands_up` | Both upright open palms raised and spread wide. |
| `timeout_t_hands` | — | `timeout` | Hands forming a perpendicular T timeout sign. |
| `two_hand_heart` | — | `hand_heart` | Two curved hands forming a heart. |
| `hands_clasped` | — | `holy` | Palms pressed/clasped together in front of chest. |
| `arms_crossed` | — | `arms_crossed` | Arms crossed over chest (Pose Full, default priority `-1`). |
| `both_palms_open_low` | — | `palms_low` | Both open palms held low below the chin. |
| `hands_on_hips` | — | `hands_on_hips` | Hands on hips with flared elbows (Pose Full). |

### Tier 4 — One-Hand + Face Relative Poses (`hand`)
| Trigger ID | Params | Default Debug Label | Description |
| --- | --- | --- | --- |
| `index_at_temple` | — | `finger_at_temple` | Index finger touching temple. |
| `shush_finger_on_lips` | — | `mute` | Upright index finger centered on lips. |
| `index_near_mouth_or_chin` | — | `finger_on_chin` | Index finger resting at mouth corner or chin. |
| `chin_v_thinking` | — | `chin_v` | Thumb+index or index+middle V cradling the chin. |

### Tier 5 — One-Hand Gestures (`hand`)
| Trigger ID | Params | Default Debug Label | Description |
| --- | --- | --- | --- |
| `ok_pinch` | `max_palm_y` | `ok` | Thumb-index OK pinch. |
| `peace_sign` | `max_palm_y` | `peace` | Victory / peace sign. |
| `thumbs_up` | `max_palm_y` | `like` | Thumbs up. |
| `thumbs_down` | `max_palm_y` | `dislike` | Thumbs down. |
| `closed_fist` | `max_palm_y` | `fist` | Closed fist raised. |
| `index_pointing_up` | `strict_erm`, `max_palm_y` | `one` | Index finger pointing skyward away from face. |
| `pointing_forward` | `max_palm_y` | `point` | Index finger pointing forward/sideways. |
| `single_stop_palm` | `max_palm_y` | `stop` | Single upright open palm facing camera. |
| `call_me` | `min_score`, `max_palm_y` | `call` | HaGRIDv2 `call` / shaka gesture. |
| `rock_on` | `min_score`, `max_palm_y` | `rock` | HaGRIDv2 `rock` / horns gesture. |
| `finger_gun` | `min_score`, `max_palm_y` | `three_gun` | HaGRIDv2 `three_gun` finger gun gesture. |
| `finger_heart` | `min_score`, `max_palm_y` | `thumb_index` | HaGRIDv2 `thumb_index` finger heart gesture. |
| `tiny_pinch` | `min_score`, `max_palm_y` | `thumb_index2` | HaGRIDv2 `thumb_index2` tiny pinch gesture. |
| `little_finger` | `min_score`, `max_palm_y` | `little_finger` | HaGRIDv2 `little_finger` pinky gesture. |
| `three_fingers` | `min_score`, `max_palm_y` | `three` | HaGRIDv2 three-finger gesture (`three`/`three2`/`three3`). |
| `four_fingers` | `min_score`, `max_palm_y` | `four` | HaGRIDv2 four-finger gesture. |
| `take_picture` | `min_score`, `max_palm_y` | `take_picture` | HaGRIDv2 `take_picture` camera frame gesture. |
| `grabbing` | `min_score`, `max_palm_y` | `grabbing` | HaGRIDv2 `grabbing` / `grip` gesture. |
| `hagrid_gesture` | `classes` (required), `label`, `min_score`, `max_palm_y` | — | Any native HaGRIDv2 class list from `hand_gesture_ml.py`. |

### Tier 6 — Facial Expressions (`face`, 0 hands + speech gate)
| Trigger ID | Params | Description |
| --- | --- | --- |
| `tongue_out` | — | Protruding tongue (`face-lens` ONNX + CIE-Lab dark-cavity guard). |
| `close_zoom_wide_eyes` | `min_zoom_ratio`, `min_face_height`, `max_pitch_delta`, `check_au5`, `block_on_tongue` | Face leaned close with wide eyes / raised brows. |
| `asymmetric_eyebrow_raise` | — | One eyebrow raised sharply while the other stays down. |
| `asymmetric_eye_wink` | `block_on_tongue` | One eye tightly closed, other eye open. |
| `eyes_squint_press_lips` | `block_on_tongue` | Eyes squinted/shut with lips pressed together. |
| `shocked_o_mouth` | `use_round_mouth`, `block_on_tongue` | Shocked O-shaped mouth + surprise/AU5/AU26. |
| `angry_frown` | `block_on_tongue` | Angry furrowed brows (AU4 / Anger emotion). |
| `extreme_side_eye_gaze` | `block_on_tongue` | Straight head with strong horizontal side-eye gaze. |
| `closed_lip_smirk` | — | Relaxed closed-lip smirk (low AU12, calm arousal). |

## 4. Optional `rules.py` Plugin Contract (Hybrid Mode)

Only add `packs/<pack_id>/rules.py` if your pack needs a pose or expression that is not yet in the Trigger Library. A plugin exports `classify(...)` and may optionally accept `declarative_classify` to fall back to `manifest.json` triggers:

```python
"""Custom rules for my_pack (augments manifest.json triggers)."""

from __future__ import annotations


def classify(
    signals,
    baseline=None,
    face_expressions_enabled: bool = True,
    declarative_classify=None,
):
    # Check a custom pose first
    if signals.face is not None and signals.face.blendshapes.get("cheekPuff", 0.0) >= 0.65:
        return "puffed_cheeks", 0.91, "Both cheeks puffed", [("puffed_cheeks", 0.91, "Both cheeks puffed")]
    # Fall back to all standard triggers defined in manifest.json
    if declarative_classify is not None:
        return declarative_classify(
            signals,
            baseline=baseline,
            face_expressions_enabled=face_expressions_enabled,
        )
    return None, 0.0, "Waiting...", []
```

Optional exports recognized in `rules.py`:
- `FACE_MEME_IDS: frozenset[str]` (overrides `kind: "face"` from manifest)
- `HAND_MEME_GESTURE_LABELS: dict[str, str]` (overrides `debug_label` from manifest)
- `summarize_debug_gestures(result) -> tuple[str, bool]`
- `summarize_debug_gesture_ascii(result) -> str`

## 5. Validation & Testing

Run the validator after adding or editing any pack:

```bash
.venv/bin/python -m meme_filter.pack_engine.validator
```

`python3 run.py --setup-only` also invokes this validator automatically after verifying assets.

For unit and integration tests:

```bash
.venv/bin/python tests/test_detector.py --fast
```

## 6. Reference Packs in This Repository

- **`packs/classic/`** — Pure JSON Pack Spec v2 (27 memes, zero `rules.py`, full priority & cross-exclusion guards handled by `triggers.py`).
- **`packs/thinking_monkey/`** — Pure JSON Pack Spec v2 (17 memes + 1 idle, zero `rules.py`, cup & phone YOLO + mixed face/pose `monkey_angry`).
- Add `packs/<pack_id>/rules.py` only when a pack needs custom logic or bespoke overlap resolution beyond `triggers.py` (see Section 4).
