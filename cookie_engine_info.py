"""Read version information from a trusted Cookie executable."""

import subprocess
import sys
from pathlib import Path

from cookie_version import ENGINE_NAME, parse_version


def identify_engine(executable):

    path = Path(executable).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    options = {}

    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW

    result = subprocess.run(
        [str(path)],
        input="uci\nquit\n",
        capture_output=True,
        text=True,
        timeout=10,
        cwd=str(path.parent),
        **options
    )

    if result.returncode != 0:
        raise RuntimeError("Engine identification failed.")

    lines = result.stdout.splitlines()

    if "uciok" not in lines:
        raise ValueError("Invalid UCI response.")

    prefix = f"id name {ENGINE_NAME} "

    for line in lines:
        if line.startswith(prefix):
            version = line[len(prefix):].strip()

            parse_version(version)

            return version

    raise ValueError("Cookie version not detected.")


if __name__ == "__main__":
    print("Installed engine version:", identify_engine(sys.argv[1]))
