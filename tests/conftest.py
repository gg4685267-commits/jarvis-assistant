"""Suite-wide guarantees.

**No test touches the network.** `JARVIS_OFFLINE` makes every optional
backend probe answer "absent" without opening a socket, instead of
discovering it the slow way.

This is not a tuning knob. `urlopen(..., timeout=1.5)` against `localhost`
with nothing listening waits the full timeout *per address family*, so a
dual-stack machine pays 3.0 s - and `build_embedder()` runs once per
`MemoryStore`, which meant roughly a third of this suite's runtime was
spent connecting to a port that has never been open on this machine.

A test that genuinely needs a live backend is marked `hardware` or
`browser` and is deselected by default (see `pyproject.toml`); such a test
should clear the variable itself, deliberately and in one place.
"""

from __future__ import annotations

import os

import pytest

from jarvis.memory import embeddings


@pytest.fixture(autouse=True, scope="session")
def _offline_by_default():
    """Forbid network probes for the whole session."""
    previous = os.environ.get(embeddings.OFFLINE_ENV)
    os.environ[embeddings.OFFLINE_ENV] = "1"
    embeddings._PROBED.clear()
    yield
    embeddings._PROBED.clear()
    if previous is None:
        os.environ.pop(embeddings.OFFLINE_ENV, None)
    else:
        os.environ[embeddings.OFFLINE_ENV] = previous
