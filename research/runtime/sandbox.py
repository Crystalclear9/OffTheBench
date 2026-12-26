"""Run each tool invocation in a clean process. The broker owns every write."""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from . import ROOT

DEFAULT_THREADS = 8
DEFAULT_MEMORY_GIB = 16


def temp_root():
    root = os.getenv("OTB_TMPDIR")
    if not root:
        return None
    Path(root).mkdir(parents=True, exist_ok=True)
    return root


async def file_io(fn, *args):
    # Cancellation cannot stop a thread. Finish its access before removing
    # the temporary directory and closing the worker's file descriptors.
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def prepare(work, script, inputs, files):
    # Seed the private plotting cache so imports need no font scan or helper thread.
    shutil.copytree(ROOT / "assets/fonts", work / "scratch")
    (work / "scratch/exports").mkdir()
    (work / "experiment.py").write_text(script)
    (work / "inputs.json").write_text(json.dumps(inputs))
    # Names are logical artifact ids. Only the broker chooses filesystem paths.
    mapping = {}
    for index, (name, content) in enumerate((files or {}).items()):
        if isinstance(content, dict):
            mapping[name] = {}
            for i, (filename, data) in enumerate(content.items()):
                path = work / f"input-{index}-{i}"
                path.write_bytes(data)
                mapping[name][filename] = path.name
        else:
            path = work / f"input-{index}"
            path.write_bytes(content)
            mapping[name] = path.name
    (work / "artifacts.json").write_text(json.dumps(mapping))


def collect(work, stdout, stderr, export, limit, status):
    stdout.seek(0)
    stderr.seek(0)
    output = stdout.read().decode(errors="replace")
    result = dict(stdout=output, log="", stderr=stderr.read().decode(errors="replace")[-3000:],
                  status=status, export=None)
    if status != "completed":
        return result
    report = work / "scratch/report.json"
    if report.is_file():
        result.update(log=output, stdout=report.read_text(errors="replace"))
    directory = work / "scratch/exports"
    if not directory.is_dir():
        result.update(status="invalid_output", error="Keep OTB_OUTPUT_DIR as a directory")
        return result
    if any(directory.iterdir()):
        if export.exists():
            result.update(status="invalid_output", error="Use either OTB_OUTPUT_FILE or OTB_OUTPUT_DIR")
            return result
        export = directory
    if export.is_symlink():
        result.update(status="invalid_output", error="Export a regular file, not a symlink")
    elif export.is_file():
        result["export"] = export.read_bytes()
    elif export.is_dir():
        paths = sorted(export.iterdir())
        if any(not p.is_file() or p.is_symlink() for p in paths):
            result.update(status="invalid_output", error="Export a flat directory of regular files")
        elif sum(p.stat().st_size for p in paths) > limit:
            result.update(status="invalid_output", error=f"Combined export exceeds {limit} bytes")
        else:
            result["export"] = {p.name: p.read_bytes() for p in paths}
    return result


class ExperimentCancelled(asyncio.CancelledError):
    def __init__(self, usage):
        super().__init__()
        self.usage = usage


async def execute(work, env, stdout, stderr, timeout, usage, start):
    # Reap this worker exactly once. Process-wide child counters mix concurrent runs.
    loop = asyncio.get_running_loop()
    done = asyncio.Event()
    with tempfile.TemporaryFile() as ready:
        env["OTB_READY_FD"] = str(ready.fileno())
        proc = subprocess.Popen(
            [sys.executable, "-IB", str(ROOT / "runtime/worker.py")],
            cwd=work, env=env, pass_fds=(ready.fileno(),),
            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
        )
        fd = os.pidfd_open(proc.pid)
        loop.add_reader(fd, done.set)
        try:
            async with asyncio.timeout(timeout):
                await done.wait()
        except (TimeoutError, asyncio.CancelledError):
            os.kill(proc.pid, signal.SIGKILL)
            raise
        finally:
            loop.remove_reader(fd)
            os.close(fd)
            _, status, stats = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            end = time.monotonic()
            ready.seek(0)
            marker = ready.read()
            usage.update(cpu_s=round(stats.ru_utime + stats.ru_stime, 6),
                         peak_rss_kib=stats.ru_maxrss, exit_code=proc.returncode)
            if marker:
                usage.update(init_s=round(float(marker) - start, 6),
                             script_s=round(end - float(marker), 6))
    return "completed" if proc.returncode == 0 else "failed"


class Pool:
    def __init__(self, slots=2, timeout=None, *, threads=DEFAULT_THREADS,
                 memory_gib=DEFAULT_MEMORY_GIB, cpu_offset=0):
        if min(slots, threads, memory_gib) < 1:
            raise ValueError("Experiment slots, threads and memory must be positive")
        self.slots = slots
        self.timeout = timeout
        self.memory_gib = memory_gib
        cpus = sorted(os.sched_getaffinity(0)) if sys.platform == "linux" else list(range(threads))
        self.threads = min(threads, len(cpus))
        self.available = asyncio.Queue()
        for slot in range(slots):
            start = cpu_offset + slot * self.threads
            self.available.put_nowait([cpus[i % len(cpus)] for i in range(start, start + self.threads)])

    def config(self):
        return dict(slots=self.slots, threads=self.threads, memory_gib=self.memory_gib,
                    timeout_s=self.timeout)

    def offline_pool(self, slots=None):
        # The batch has finished all online work. Stay within its CPU and memory
        # envelope and avoid overlapping CPU masks when choosing automatic parallelism.
        if slots is None:
            cpus = len(os.sched_getaffinity(0)) if sys.platform == "linux" else (os.cpu_count() or 1)
            slots = min(2, self.slots, max(1, cpus // self.threads))
        if slots not in (1, 2) or slots > self.slots:
            raise ValueError("Use one or two audit slots within --slots")
        return Pool(slots, self.timeout, threads=self.threads, memory_gib=self.memory_gib,
                    cpu_offset=self.slots * self.threads)

    @asynccontextmanager
    async def reserve(self):
        cpus = await self.available.get()
        try:
            yield cpus
        finally:
            self.available.put_nowait(cpus)

    async def run(self, script, data, inputs, files=None):
        queued = time.monotonic()
        usage = {}
        try:
            async with self.reserve() as cpus:
                start = time.monotonic()
                usage["queue_s"] = round(start - queued, 6)
                try:
                    result = await self._run(script, data, inputs, files, cpus, usage, start)
                finally:
                    usage["elapsed_s"] = round(time.monotonic() - start, 6)
                return {**result, **usage}
        except asyncio.CancelledError as exc:
            if "queue_s" not in usage:
                usage["queue_s"] = round(time.monotonic() - queued, 6)
            raise ExperimentCancelled(usage) from exc

    async def _run(self, script, data, inputs, files, cpus, usage, start):
        tmp = temp_root()
        with tempfile.TemporaryDirectory(prefix="otb-", dir=tmp) as directory:
            work = Path(directory)
            await file_io(prepare, work, script, inputs, files)
            export = work / "scratch" / "export"
            limit = max(16 << 20, 4 * Path(data).stat().st_size)
            # The interpreter sees a fresh directory and the read-only project input.
            env = dict(
                OTB_EXPORT_BYTES=str(limit),
                OTB_DATA=str(data),
                OTB_OUTPUT_FILE=str(export),
                OTB_OUTPUT_DIR=str(work / "scratch/exports"),
                OTB_OUTPUT=str(export),  # Historical scripts created either a file or a directory here.
                OTB_CPUS=",".join(map(str, cpus)),
                OTB_MEMORY_GIB=str(self.memory_gib),
                OMP_NUM_THREADS=str(self.threads),
                OMP_THREAD_LIMIT=str(self.threads),
                OPENBLAS_NUM_THREADS=str(self.threads),
                MKL_NUM_THREADS=str(self.threads),
                NUMEXPR_NUM_THREADS=str(self.threads),
                MPLBACKEND="Agg",
                JOBLIB_MULTIPROCESSING="0",
                ARROW_DEFAULT_MEMORY_POOL="system",
                CUDA_VISIBLE_DEVICES="",
                HOME=directory,
                TMPDIR=str(work / "scratch"),
                MPLCONFIGDIR=str(work / "scratch"),
                LANG="C.UTF-8",
            )
            with tempfile.TemporaryFile(dir=tmp) as stdout, tempfile.TemporaryFile(dir=tmp) as stderr:
                try:
                    status = await execute(work, env, stdout, stderr, self.timeout, usage, start)
                except TimeoutError:
                    status = "timeout"
                return await file_io(collect, work, stdout, stderr, export, limit, status)
