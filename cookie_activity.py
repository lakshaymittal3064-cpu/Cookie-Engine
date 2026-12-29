"""Cooperative engine activity and update activation locks."""

import os
import stat
import errno

from contextlib import contextmanager

from cookie_installation import (
    validate_installation,
    inspect_path,
    InstallationError
)


LOCK_NAME = "installation.lock"


class EngineBusyError(InstallationError):
    pass


def acquire_windows(fd, exclusive):

    import ctypes
    import msvcrt

    from ctypes import wintypes

    class OVERLAPPED(ctypes.Structure):

        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE)
        ]

    kernel = ctypes.WinDLL(
        "kernel32", use_last_error=True
    )

    lock_file = kernel.LockFileEx

    lock_file.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED)
    ]

    lock_file.restype = wintypes.BOOL

    flags = 0x00000001

    if exclusive:
        flags |= 0x00000002

    overlapped = OVERLAPPED()

    handle = msvcrt.get_osfhandle(fd)

    success = lock_file(
        handle,
        flags,
        0,
        1,
        0,
        ctypes.byref(overlapped)
    )

    if not success:

        error = ctypes.get_last_error()

        if error in (32, 33):

            raise EngineBusyError(
                "Another engine or update holds the installation lock."
            )

        raise InstallationError(
            f"Unable to acquire Windows lock: {error}"
        )


def acquire_posix(fd, exclusive):

    import fcntl

    flags = (
        fcntl.LOCK_EX if exclusive
        else fcntl.LOCK_SH
    )

    try:

        fcntl.flock(
            fd,
            flags | fcntl.LOCK_NB
        )

    except OSError as exc:

        if exc.errno in (
            errno.EACCES,
            errno.EAGAIN
        ):

            raise EngineBusyError(
                "Another engine or update holds the installation lock."
            ) from exc

        raise InstallationError(
            "Unable to acquire installation lock."
        ) from exc


def validate_lock_file(info):

    if not stat.S_ISREG(info.st_mode):

        raise InstallationError(
            "Installation lock is not a regular file."
        )

    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 0x400
        or info.st_nlink != 1
    ):

        raise InstallationError(
            "Unsafe installation lock file."
        )


@contextmanager
def installation_lock(root, exclusive=False):

    root = validate_installation(root)

    path = root / LOCK_NAME

    flags = (
        os.O_RDWR
        | os.O_CREAT
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )

    try:

        if os.path.lexists(path):

            validate_lock_file(
                inspect_path(path)
            )

        fd = os.open(path, flags, 0o600)

    except OSError as exc:

        raise InstallationError(
            "Unable to open installation lock."
        ) from exc

    try:

        opened = os.fstat(fd)
        current = inspect_path(path)

        validate_lock_file(opened)
        validate_lock_file(current)

        if not os.path.samestat(opened, current):

            raise InstallationError(
                "Installation lock changed unexpectedly."
            )

        if os.name == "nt":

            acquire_windows(fd, exclusive)

        elif os.name == "posix":

            acquire_posix(fd, exclusive)

        else:

            raise InstallationError(
                "Unsupported locking platform."
            )

        yield

    finally:

        os.close(fd)


def engine_session(root):

    return installation_lock(
        root,
        exclusive=False
    )


def update_activation(root):

    return installation_lock(
        root,
        exclusive=True
    )


def hold_managed_engine_session(version):

    import atexit

    from contextlib import ExitStack

    from cookie_activation import read_state
    from cookie_updater import detect_platform

    raw_root = os.environ.get(
        "COOKIE_MANAGED_INSTALLATION_ROOT"
    )

    if raw_root is None:
        return

    root = validate_installation(raw_root)

    target, _ = detect_platform()

    stack = ExitStack()

    try:

        stack.enter_context(engine_session(root))

        state = read_state(root, target)

        if state is None or state["active"] != version:

            raise InstallationError(
                "Managed engine version is no longer active."
            )

        # Keep the lock until interpreter shutdown,
        # including the lifetime of non-daemon threads.
        atexit.register(stack.close)

    except BaseException:

        stack.close()

        raise
