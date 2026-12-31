"""Several videos at once, each worker process taking one video at a time.

Unlike ``ProcessPoolExecutor``, a worker that dies (out of memory, a crash in a
native library) costs only the video it was on: it is reported as failed, a new
worker takes its place and the rest of the batch carries on. Stopping is
orderly: no new video is started and every worker saves what it has.
"""

from __future__ import annotations

import multiprocessing as mp
import signal
import threading
from collections import deque
from multiprocessing.connection import wait
from typing import Callable

from polytrack import run_control
from polytrack.run_control import FAILED, NOT_STARTED, STOPPED, RunControl, VideoOutcome, send_order


def _worker(conn, target: Callable) -> None:
    # Ctrl-C in a terminal reaches every process; the parent passes the stop on
    # through the control file, so that no worker is cut off while saving.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: run_control.request_stop())

    # If the parent is killed, save and end instead of working on for hours.
    def follow_parent() -> None:
        mp.parent_process().join()
        run_control.request_stop()

    threading.Thread(target=follow_parent, daemon=True).start()
    while True:
        try:
            item = conn.recv()
            if item is None:
                return
            conn.send(target(item))
        except (EOFError, OSError):      # the parent has gone
            return


def run_videos(target: Callable, items: list, num_workers: int, control_file: str,
               orders: RunControl, on_start: Callable, on_result: Callable) -> bool:
    """Call ``target(item)`` for every item in worker processes. Calls
    ``on_start(item)`` and ``on_result(item, outcome)`` here, in this process.
    `control_file` must be the file the workers watch (ENV_CONTROL); pause, run
    and stop from `orders` are passed on to it. Returns True if the batch was stopped."""
    ctx = mp.get_context("spawn")        # each worker needs its own clean CUDA context
    waiting = deque(items)
    workers: dict = {}                   # connection -> [process, current item or None]

    def start_worker() -> None:
        ours, theirs = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(theirs, target))
        # A child inherits an ignored signal, so Ctrl-C while it is still
        # importing does not kill it.
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            process.start()
        finally:
            signal.signal(signal.SIGINT, previous)
        theirs.close()
        workers[ours] = [process, None]

    def give_work(conn) -> None:
        item = waiting.popleft()
        try:
            conn.send(item)
        except OSError:                  # died while idle: the video goes to a new worker
            waiting.appendleft(item)
            retire(conn)
            return
        workers[conn][1] = item
        on_start(item)

    def retire(conn) -> int | None:
        process, _ = workers.pop(conn)
        conn.close()
        process.join(timeout=30)
        return process.exitcode

    stopping = False
    passed_on = ""
    with run_control.signals_set_a_flag():
        try:
            while waiting or any(item is not None for _, item in workers.values()):
                order = "stop" if stopping else orders.order()
                if order != passed_on:
                    send_order(control_file, order or "run")
                    passed_on = order
                if order == "stop":
                    stopping = True
                    while waiting:
                        on_result(waiting.popleft(), VideoOutcome(NOT_STARTED))
                while waiting and len(workers) < min(num_workers, len(items)):
                    if any(item is None for _, item in workers.values()):
                        break
                    start_worker()
                    give_work(next(c for c, (_, item) in workers.items() if item is None))
                for conn in [c for c, (_, item) in workers.items() if item is None]:
                    if waiting:
                        give_work(conn)
                busy = [c for c, (_, item) in workers.items() if item is not None]
                for conn in wait(busy, timeout=0.5) if busy else ():
                    item = workers[conn][1]
                    try:
                        outcome = conn.recv()
                    except (EOFError, OSError):
                        code = retire(conn)
                        outcome = VideoOutcome(STOPPED if stopping else FAILED, detail=(
                            f"its worker process ended unexpectedly (exit code {code}); the computer may have "
                            "run out of memory. Try fewer videos at once"))
                    else:
                        workers[conn][1] = None
                    on_result(item, outcome)
                    if outcome.ends_batch:       # it saw the stop before we did
                        stopping = True
        except KeyboardInterrupt:        # a second Ctrl-C: stop now, without saving
            stopping = True
            for process, item in list(workers.values()):
                process.kill()
                if item is not None:
                    on_result(item, VideoOutcome(STOPPED, detail="ended at once, without saving"))
            while waiting:
                on_result(waiting.popleft(), VideoOutcome(NOT_STARTED))
        finally:
            for conn in list(workers):
                try:
                    conn.send(None)
                except OSError:
                    pass
            for conn in list(workers):
                retire(conn)
    return stopping
