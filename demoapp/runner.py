"""Runs the methods of the app in parallel worker processes and reports progress to Qt.

The pool is created on the first run and kept alive, so later runs skip the start-up
(importing torch and loading the world model in each worker).
"""
import multiprocessing as mp
import queue
from concurrent.futures import ProcessPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal

from demoapp import worker
from demoapp.trace import RunResult
from uavnav.scenes.io import scene_to_dict


class RunController(QObject):
    progress = Signal(int, float)          # view index, simulated time (s)
    finished_one = Signal(int, object)     # view index, RunResult
    failed = Signal(int, str)              # view index, error text
    all_done = Signal()

    def __init__(self, n_workers, parent=None):
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self._queue = self._ctx.Queue()
        self._n = n_workers
        self._pool = None
        self._futures = {}
        self._run_id = 0
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self):
        return bool(self._futures)

    def start(self, scene, methods, sensor, model_set, options):
        """Run every method key in `methods` on `scene`; results arrive by finished_one."""
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self._n, mp_context=self._ctx, initializer=worker.init_worker,
                                             initargs=(self._queue,))
        self._run_id += 1
        sd = scene_to_dict(scene)
        self._futures = {}
        for i, key in enumerate(methods):
            job = dict(run_id=self._run_id, index=i, method=key, scene=sd, sensor=sensor, model_set=model_set,
                       options=options)
            self._futures[i] = self._pool.submit(worker.run_job, job)
        self._timer.start()

    def _poll(self):
        while True:
            try:
                rid, i, t = self._queue.get_nowait()
            except queue.Empty:
                break
            if rid == self._run_id and i in self._futures:
                self.progress.emit(i, t)
        for i, f in list(self._futures.items()):
            if not f.done():
                continue
            del self._futures[i]
            try:
                rid, idx, packed = f.result()
                self.finished_one.emit(idx, RunResult(packed))
            except Exception as e:                      # noqa: BLE001 - shown to the user
                self.failed.emit(i, f"{type(e).__name__}: {e}")
        if not self._futures:
            self._timer.stop()
            self.all_done.emit()

    def shutdown(self):
        self._timer.stop()
        if self._pool is not None:
            procs = list(getattr(self._pool, "_processes", {}).values())
            self._pool.shutdown(wait=False, cancel_futures=True)
            for p in procs:
                if p.is_alive():
                    p.terminate()
            self._pool = None
