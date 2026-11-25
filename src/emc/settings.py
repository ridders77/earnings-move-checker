"""Local settings read from ``<repo>/.env`` (gitignored, never committed).

The file holds one ``NAME=value`` per line; blank lines and lines starting
with ``#`` are ignored, and surrounding quotes on the value are stripped.
A real environment variable with the same name wins over the file, so a
setting can be overridden for one run without editing ``.env``.

Settings used so far:
  * ``SEC_USER_AGENT``: the contact SEC asks every EDGAR client to declare,
    e.g. ``Jane Doe jane@example.com``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from emc.paths import REPO_ROOT

log = logging.getLogger(__name__)

ENV_FILE = REPO_ROOT / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a ``.env`` file into {NAME: value}. A missing file gives {}."""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for n, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep or not name.strip():
            log.warning("%s line %d ignored: not NAME=value", path.name, n)
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[name.strip()] = value
    return out


def get_setting(name: str, env_file: Path | None = None) -> str | None:
    """Value of ``name``: the environment first, then ``.env``; None if unset or empty."""
    value = os.environ.get(name)
    if value is None:
        value = read_env_file(env_file or ENV_FILE).get(name)
    return value.strip() or None if value is not None else None
