"""On-demand checks against public, stable Meme Booth releases."""

import re
from pathlib import Path

import requests

LATEST_RELEASE = "https://api.github.com/repos/trhming/cv-meme-booth/releases/latest"


def project_version() -> str:
    # The launcher also supports Python 3.10, which predates tomllib.
    metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'^version\s*=\s*"(\d+\.\d+\.\d+)"', metadata.read_text(encoding="utf-8"), re.M)
    if not match:
        raise ValueError("Missing project version")
    return match[1]


def check_for_updates() -> dict[str, str]:
    """Run on the requesting HTTP thread, never on the frame processing loop."""
    result = {"status": "error"}
    try:
        current = project_version()
        result["current"] = current
        response = requests.get(LATEST_RELEASE, timeout=(3, 5))
        if response.status_code == 404:
            return {**result, "status": "unpublished"}
        response.raise_for_status()
        release = response.json()
        if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
            return result
        tag = str(release.get("tag_name", ""))
        if not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
            return result
        latest = tag.removeprefix("v")
        newer = tuple(map(int, latest.split("."))) > tuple(map(int, current.split(".")))
        return {**result, "status": "available" if newer else "current", "latest": latest}
    except (OSError, ValueError, requests.RequestException):
        return result
