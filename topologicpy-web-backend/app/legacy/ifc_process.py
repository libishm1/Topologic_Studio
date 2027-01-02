"""Runs ``ifc_contract`` in a process of its own, one at a time.

The native reader can end the process it runs in: a placement that refers to
itself overflows its stack, which no ``except`` sees. Here that ends the
child, and the server and every other visitor's graph stay. The memory a
conversion took goes back to the machine with it.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from ..config import settings
from ..graphs import navigation_check, topologic_engine
from ..limits import heavy_work
from .ifc_contract import TOLD

logger = logging.getLogger("topologic-studio")

#: Ends each answer that the page's own reader could do better.
IN_THE_BROWSER = "Open it with Open IFC instead: that runs in the browser."
INSTEAD = ", or use Open IFC: that runs in the browser"

_ROOT = Path(__file__).resolve().parents[2]
#: Seconds between looks at the time and the memory of a conversion.
_LOOK = 0.25


def convert(source: str, **options) -> str:
    """The path of a JSON file with the contract of the IFC at ``source``."""
    with heavy_work(INSTEAD):
        navigation_check.forget()
        topologic_engine.forget()
        handle, target = tempfile.mkstemp(suffix=".json")
        os.close(handle)
        try:
            code = _run([sys.executable, "-m", "app.legacy.ifc_contract", source, target, json.dumps(options)])
            if code == 0:
                return target
            if code == TOLD:
                with open(target, encoding="utf-8") as told:
                    why = json.load(told)
                raise HTTPException(status_code=why["status"], detail=why["detail"])
            logger.warning("The IFC reader ended with code %s", code)
            if code == 1:  # An error in Python, written to the log by the child itself.
                raise HTTPException(status_code=500, detail=f"The server could not convert this model. {IN_THE_BROWSER}")
            if code == -9:  # Linux ends the process that main() offers it when the memory runs out.
                raise HTTPException(status_code=413, detail=f"The server ran out of memory on this model. {IN_THE_BROWSER}")
            raise HTTPException(
                status_code=422,
                detail="The IFC reader stopped on this file: it may be damaged, or a part of it may refer to itself.",
            )
        except BaseException:
            remove(target)
            raise


def _run(command) -> int:
    """The exit code of ``command``, which is stopped past its time or memory."""
    # No fork of the server's own memory and no open sockets passed on: this is
    # subprocess's default on Linux too, and needs no start method.
    child = subprocess.Popen(command, cwd=_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + settings.max_ifc_seconds
    try:
        while True:
            try:
                return child.wait(timeout=_LOOK)
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() > deadline:
                raise HTTPException(
                    status_code=422,
                    detail=f"Reading this model took more than {settings.max_ifc_seconds:g} s, so it was stopped. {IN_THE_BROWSER}",
                )
            if _resident_mib(child.pid) > settings.max_ifc_memory_mib:
                raise HTTPException(
                    status_code=413,
                    detail=f"Reading this model took more than {settings.max_ifc_memory_mib} MB of memory, "
                    f"more than this server has for it, so it was stopped. {IN_THE_BROWSER}",
                )
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def _resident_mib(pid: int) -> float:
    """The memory a process holds, in MiB; 0 on a system without /proc.

    Looked at from outside rather than set as a limit on the process: past such
    a limit the reader leaves out the elements it has no room for, and the
    model would come back with parts missing and no word of it.
    """
    try:
        with open(f"/proc/{pid}/statm") as about:
            return int(about.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, IndexError, ValueError):
        return 0.0


def remove(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


class Answer(FileResponse):
    """The contract sent from its file, so that the server never holds the
    whole of it. The file goes afterwards, also when the reader has left."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            remove(self.path)
