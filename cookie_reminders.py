"""Persistent update reminder policy."""

import time

from cookie_version import parse_version


def reminder_active(settings, version, now=None):

    now = time.time() if now is None else now

    try:
        same_version = (
            parse_version(settings["remind_version"])
            == parse_version(version)
        )
    except (ValueError, KeyError, TypeError):
        return False

    return (
        same_version
        and settings["remind_until"] > now
    )


def postpone_update(settings, version, now=None):

    parse_version(version)

    now = time.time() if now is None else now

    hours = settings["reminder_hours"]

    if type(hours) is not int or hours not in (1, 12, 24, 72, 168):
        raise ValueError("Invalid reminder duration.")

    updated = settings.copy()

    updated["remind_version"] = version

    updated["remind_until"] = int(now) + hours * 3600

    return updated
