"""Shared display language for a single running booth and its CV workers."""

import json
from pathlib import Path

DEFAULT_LANGUAGE = "en"
LANGUAGES = (DEFAULT_LANGUAGE, "vi")
_language = DEFAULT_LANGUAGE
_VI = json.loads(Path(__file__).with_name("vi.json").read_text(encoding="utf-8"))


def set_language(language: str) -> None:
    global _language
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    _language = language


def get_language() -> str:
    return _language


def tr(message: str, *args) -> str:
    """Translate English UI text before interpolating values such as device names."""
    template = _VI.get(message, message) if _language == "vi" else message
    return template.format(*args) if args else template


def browser_script(web_dir: Path) -> bytes:
    """Serve the same translations and initial language on both HTTP servers."""
    config = json.dumps({"language": get_language(), "vi": _VI}, ensure_ascii=False)
    return f"const boothLocale = {config};\n".encode() + (web_dir / "i18n.js").read_bytes()
