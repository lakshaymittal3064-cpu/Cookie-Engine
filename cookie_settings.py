"""Persistent local settings for Cookie Manager."""

import json
import os
import sys
import tempfile

from pathlib import Path
from cookie_version import parse_version


DEFAULT_SETTINGS = {
    "engine_path": "",
    "auto_check_updates": True,
    "release_channel": "stable",
    "update_mode": "notify",
    "show_update_popup": True,
    "keep_previous_version": True,
    "auto_update_models": False,
    "theme": "dark",
    "reminder_hours": 24,
    "remind_until": 0,
    "remind_version": ""
}


def settings_path():

    if sys.platform == "win32":
        base = Path(os.environ.get(
            "LOCALAPPDATA",
            str(Path.home() / "AppData" / "Local")
        ))

    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"

    else:
        base = Path(os.environ.get(
            "XDG_CONFIG_HOME",
            str(Path.home() / ".config")
        ))

    return base / "CookieEngine" / "settings.json"


def normalize_settings(data):

    result = DEFAULT_SETTINGS.copy()

    if not isinstance(data, dict):
        return result

    if isinstance(data.get("engine_path"), str):
        result["engine_path"] = data["engine_path"]

    if type(data.get("auto_check_updates")) is bool:
        result["auto_check_updates"] = data["auto_check_updates"]

    choices = {
        "update_mode": ("notify", "download", "install", "manual"),
        "release_channel": ("stable", "beta", "experimental"),
        "theme": ("dark", "light", "system")
    }

    for key, allowed in choices.items():
        value = data.get(key)
        if isinstance(value, str) and value in allowed:
            result[key] = value

    for key in (
        "show_update_popup",
        "keep_previous_version",
        "auto_update_models"
    ):
        if type(data.get(key)) is bool:
            result[key] = data[key]

    if result["update_mode"] == "manual":
        result["auto_check_updates"] = False

    hours = data.get("reminder_hours")

    if type(hours) is int and hours in (1, 12, 24, 72, 168):
        result["reminder_hours"] = hours

    version = data.get("remind_version")

    if isinstance(version, str) and version:
        try:
            parse_version(version)

            until = data.get("remind_until")

            if type(until) is int and until >= 0:
                result["remind_version"] = version
                result["remind_until"] = until

        except ValueError:
            pass

    return result


def load_settings(path=None):

    path = Path(path) if path is not None else settings_path()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

    except (FileNotFoundError, json.JSONDecodeError, UnicodeError):
        return DEFAULT_SETTINGS.copy()

    return normalize_settings(data)


def _replace_settings_file(source, destination):

    """Retry temporary Windows file-access errors."""

    import time

    retry_delays = (0.05, 0.1, 0.2, 0.4, 0.8)

    for attempt in range(len(retry_delays) + 1):

        try:

            os.replace(source, destination)

            return

        except PermissionError as exc:

            retryable = (
                getattr(exc, "winerror", None)
                in (5, 32, 33)
            )

            if not retryable or attempt == len(retry_delays):
                raise

            time.sleep(retry_delays[attempt])


def save_settings(settings, path=None):

    path = Path(path) if path is not None else settings_path()

    path.parent.mkdir(parents=True, exist_ok=True)

    data = normalize_settings(settings)

    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False
        ) as handle:

            temporary = Path(handle.name)

            json.dump(data, handle, indent=4)
            handle.flush()
            os.fsync(handle.fileno())

        _replace_settings_file(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return path
