"""Keep MediaPipe's and OpenCV's start-up messages off the user's terminal.

Those messages are written by C++ code straight to stderr, so Python's logging
settings cannot stop them. While the noisy step runs, stderr is read through a
pipe: known start-up messages go to the "signdetector" logger at DEBUG level and
every other line is passed on to the real stderr. Nothing is written to a file.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from contextlib import contextmanager

log = logging.getLogger("signdetector")

_NOISE = re.compile(
    rb"WARNING: All log messages before absl"
    rb"|[IW]\d{4} \d\d:\d\d:"                       # absl info and warnings; errors (E, F) stay visible
    rb"|INFO: Created TensorFlow Lite"
    rb"|\[ ?(WARN|INFO|DEBUG|ERROR): ?\d+@"           # OpenCV: a failed open raises a Python error instead
    rb"|OpenCV: "
    rb"|\[[\w, ]+ @ 0x"                               # FFmpeg, about a damaged video
)
_lock = threading.RLock()       # stderr belongs to the whole process: one redirect at a time


def _forward(read_fd: int, real_fd: int, hidden: list) -> None:
    with os.fdopen(read_fd, "rb") as pipe:
        for line in pipe:
            if _NOISE.match(line):
                hidden.append(line.decode("utf-8", "replace").rstrip())
            else:
                os.write(real_fd, line)


@contextmanager
def quiet():
    """Hide known start-up messages while the block runs."""
    with _lock:
        try:
            real = os.dup(2)
        except OSError:         # no stderr at all, for example a windowed app
            yield
            return
        read_fd, write_fd = os.pipe()
        hidden: list = []
        reader = threading.Thread(target=_forward, args=(read_fd, real, hidden), daemon=True)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        reader.start()
        try:
            yield
        finally:
            os.dup2(real, 2)    # also closes the pipe's last writer, which ends the reader
            reader.join(timeout=2.0)
            if not reader.is_alive():
                os.close(real)
            for line in hidden:     # after restoring stderr, in case a handler prints there
                log.debug("%s", line)
