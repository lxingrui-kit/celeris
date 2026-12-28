"""Standalone OS-kernel exclusive GPU lock & human-readable anti-collision guard for Celeris.

Zero external dependencies and zero coupling to any scheduler library:
  - Uses the canonical OS-kernel mutex name (`Local\\\\GPU_Exclusive_<key>` on Windows via
    `CreateMutexW`, or abstract Unix socket `\\0gpu_exclusive_<key>` on Linux).
  - Any standalone `Celeris` instance, `pytest` probe, or external scheduler following the same
    OS-kernel naming convention and `GPU_EXCLUSIVE_LOCK_HELD` parent-inheritance env var
    automatically serializes per GPU without importing each other.
  - Process crash / `SIGKILL` / `TerminateProcess` instantaneously frees the kernel object
    (zero stale disk lockfiles, zero deadlocks).
  - Waiting and timeout messages explicitly state that this is an *intentional anti-collision
    guard* (identifying the active owner PID/label), NOT a bug or crash.
"""
from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import errno
import json
import os
import queue
import re
import socket
import sys
import tempfile
import threading
import time
from typing import Any

DEFAULT_GPU_LOCK_WAIT_SEC: float = 1800.0
GPU_LOCK_HELD_ENV: str = "GPU_EXCLUSIVE_LOCK_HELD"
GPU_LOCK_DISABLE_ENV: str = "GPU_LOCK_DISABLE"
GPU_LOCK_WAIT_ENV: str = "GPU_LOCK_WAIT_SEC"

_LOCK_GUARD = threading.Lock()
_LOCAL_HELD: dict[str, dict[str, Any]] = {}


class GPUExclusiveLockTimeoutError(TimeoutError):
    """Raised when the intentional machine-wide GPU anti-collision guard times out waiting for a busy GPU."""

    def __init__(
        self,
        message: str,
        *,
        gpu_key: str = "",
        wait_sec: float = 0.0,
        owner_info: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.gpu_key = str(gpu_key)
        self.wait_sec = float(wait_sec)
        self.owner_info = dict(owner_info) if isinstance(owner_info, dict) else {}


def gpu_lock_disabled() -> bool:
    return os.environ.get(GPU_LOCK_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def default_gpu_lock_wait_sec(override: float | None = None) -> float:
    if override is not None:
        return max(0.0, float(override))
    raw = os.environ.get(GPU_LOCK_WAIT_ENV, "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_GPU_LOCK_WAIT_SEC


def gpu_lock_key(gpu: int | str | Any = 0) -> str:
    """Resolve canonical physical GPU lock key (e.g. `gpu0`), respecting `CUDA_VISIBLE_DEVICES`."""
    idx_str: str | None = None
    if isinstance(gpu, int):
        idx_str = str(max(0, int(gpu)))
    elif hasattr(gpu, "type") and hasattr(gpu, "index"):
        dev_idx = getattr(gpu, "index", None)
        idx_str = str(0 if dev_idx is None else max(0, int(dev_idx)))
    else:
        s = str(gpu or "0").strip()
        if s.lower().startswith("cuda:"):
            s = s.split(":", 1)[1].strip()
        elif s.lower() == "cuda":
            s = "0"
        elif s.lower().startswith("gpu") and s[3:].isdigit():
            return f"gpu{int(s[3:])}"
        idx_str = s or "0"

    if idx_str.isdigit():
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd:
            parts = [p.strip() for p in cvd.split(",") if p.strip()]
            li = int(idx_str)
            if 0 <= li < len(parts):
                mapped = parts[li]
                if mapped.isdigit():
                    return f"gpu{int(mapped)}"
                clean = re.sub(r"[^a-zA-Z0-9_-]", "_", mapped)[:48]
                return f"gpu_{clean}"
        return f"gpu{int(idx_str)}"

    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", idx_str)[:48]
    return f"gpu_{clean}"


def parent_holds_gpu_lock(key: str) -> bool:
    raw = os.environ.get(GPU_LOCK_HELD_ENV, "").strip()
    if not raw:
        return False
    held = {p.strip() for p in raw.split(",") if p.strip()}
    return key in held or "*" in held


def _owner_meta_path(key: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"gpu_exclusive_{key}.owner.json")


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return ctypes.get_last_error() == 5
            try:
                code = wintypes.DWORD(0)
                if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return int(code.value) == STILL_ACTIVE
                return True
            finally:
                k32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def read_gpu_lock_owner(key: str) -> dict[str, Any]:
    p = _owner_meta_path(key)
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            return {}
        pid = int(doc.get("pid") or 0)
        if pid > 0 and not _pid_is_alive(pid):
            return {}
        return doc
    except Exception:
        return {}


def _write_owner_meta(key: str, *, owner: str, label: str) -> None:
    p = _owner_meta_path(key)
    doc = {
        "pid": os.getpid(),
        "owner": str(owner or "celeris"),
        "label": str(label or ""),
        "gpu_key": str(key),
        "started_at": round(time.time(), 2),
        "argv_hint": " ".join(sys.argv[:3])[:160],
    }
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False)
        os.replace(tmp, p)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _clear_owner_meta(key: str) -> None:
    p = _owner_meta_path(key)
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and int(doc.get("pid") or 0) == os.getpid():
            os.remove(p)
    except Exception:
        pass


def _format_owner_summary(owner_info: dict[str, Any] | None) -> str:
    if not owner_info:
        return "an active external process (metadata unavailable)"
    bits: list[str] = []
    if owner_info.get("owner"):
        bits.append(f"owner={owner_info['owner']}")
    if owner_info.get("pid"):
        bits.append(f"pid={owner_info['pid']}")
    if owner_info.get("label"):
        bits.append(f"job={owner_info['label']!r}")
    st = owner_info.get("started_at")
    if isinstance(st, (int, float)) and st > 0:
        bits.append(f"held={max(0, int(time.time() - float(st)))}s")
    return ", ".join(bits) if bits else "an active external process"


def _format_wait_message(key: str, *, owner_info: dict[str, Any] | None, waited_s: float, timeout_s: float) -> str:
    waited_part = f" [waited {waited_s:.0f}s/{timeout_s:.0f}s]" if waited_s >= 1.0 else ""
    return (
        f"[GPU-LOCK] Intentional anti-collision guard: {key} is currently exclusively occupied by "
        f"another active process ({_format_owner_summary(owner_info)}).{waited_part} "
        f"Waiting cleanly in queue instead of colliding/OOMing... "
        f"(env: {GPU_LOCK_WAIT_ENV}={timeout_s:.0f}s, {GPU_LOCK_DISABLE_ENV}=1 to override)"
    )


def _format_timeout_message(key: str, *, owner_info: dict[str, Any] | None, waited_s: float, timeout_s: float) -> str:
    pid_h = owner_info.get("pid") if isinstance(owner_info, dict) else None
    action_hint = f"wait for pid={pid_h} to finish" if pid_h else "wait for the active GPU job to finish"
    return (
        f"[GPU-LOCK][BLOCKED] Intentional GPU anti-collision guard aborted after waiting {waited_s:.1f}s: "
        f"{key} is exclusively held by another active process ({_format_owner_summary(owner_info)}). "
        f"This is NOT a crash or code bug — concurrent model execution on the same GPU is intentionally "
        f"blocked to prevent VRAM OOM and severe bandwidth throttling. "
        f"Action: {action_hint} and retry, select another GPU via CUDA_VISIBLE_DEVICES, "
        f"increase {GPU_LOCK_WAIT_ENV} (current={timeout_s:.0f}s), or set {GPU_LOCK_DISABLE_ENV}=1 to force override."
    )


class _WindowsMutexWorker:
    """Thread-affine owner thread for Windows CreateMutexW / ReleaseMutex."""

    def __init__(self) -> None:
        self._req_q: "queue.Queue[tuple[str, Any, queue.Queue[Any]]]" = queue.Queue()
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        self._k32.CreateMutexW.restype = wintypes.HANDLE
        self._k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._k32.WaitForSingleObject.restype = wintypes.DWORD
        self._k32.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self._k32.ReleaseMutex.restype = wintypes.BOOL
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32.CloseHandle.restype = wintypes.BOOL
        self._thr = threading.Thread(target=self._loop, name="celeris-gpu-lock-win", daemon=True)
        self._thr.start()

    def _loop(self) -> None:
        WAIT_OBJECT_0 = 0x00000000
        WAIT_ABANDONED = 0x00000080
        while True:
            op, arg, resp_q = self._req_q.get()
            try:
                if op == "try_acquire":
                    name, wait_ms = arg
                    h = self._k32.CreateMutexW(None, False, str(name))
                    if not h:
                        resp_q.put(("err", OSError(f"CreateMutexW({name!r}) failed: err={ctypes.get_last_error()}")))
                        continue
                    rc = int(self._k32.WaitForSingleObject(h, int(wait_ms)))
                    if rc in (WAIT_OBJECT_0, WAIT_ABANDONED):
                        resp_q.put(("ok", (int(h), rc == WAIT_ABANDONED)))
                    else:
                        self._k32.CloseHandle(h)
                        resp_q.put(("busy", rc))
                elif op == "release":
                    h = wintypes.HANDLE(int(arg))
                    try:
                        self._k32.ReleaseMutex(h)
                    finally:
                        self._k32.CloseHandle(h)
                    resp_q.put(("ok", None))
            except Exception as exc:
                resp_q.put(("err", exc))

    def try_acquire(self, name: str, wait_ms: int = 0) -> tuple[bool, int | None, bool]:
        rq: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        self._req_q.put(("try_acquire", (name, int(wait_ms)), rq))
        status, val = rq.get()
        if status == "ok":
            h_int, abandoned = val
            return True, int(h_int), bool(abandoned)
        if status == "busy":
            return False, None, False
        raise val

    def release(self, handle: int) -> None:
        rq: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        self._req_q.put(("release", int(handle), rq))
        status, val = rq.get()
        if status == "err":
            raise val


_WIN_WORKER: _WindowsMutexWorker | None = None
_WIN_WORKER_LOCK = threading.Lock()


def _get_win_worker() -> _WindowsMutexWorker:
    global _WIN_WORKER
    if _WIN_WORKER is None:
        with _WIN_WORKER_LOCK:
            if _WIN_WORKER is None:
                _WIN_WORKER = _WindowsMutexWorker()
    return _WIN_WORKER


def _os_try_acquire(key: str, *, poll_ms: int = 0) -> tuple[bool, str, Any, bool]:
    if os.name == "nt":
        ok, h, abandoned = _get_win_worker().try_acquire(f"Local\\GPU_Exclusive_{key}", wait_ms=poll_ms)
        return ok, "win", h, abandoned
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(f"\0gpu_exclusive_{key}".encode("utf-8"))
        return True, "unix", sock, False
    except OSError as exc:
        try:
            sock.close()
        except OSError:
            pass
        if exc.errno in (errno.EADDRINUSE, errno.EACCES):
            return False, "unix", None, False
        try:
            import fcntl  # type: ignore[import-not-found]

            lock_p = os.path.join(tempfile.gettempdir(), f"gpu_exclusive_{key}.lock")
            fd = open(lock_p, "a+", encoding="utf-8")
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True, "file", fd, False
            except BlockingIOError:
                fd.close()
                return False, "file", None, False
        except Exception:
            return True, "noop", None, False


def _os_release(backend: str, handle: Any) -> None:
    if handle is None:
        return
    if backend == "win":
        try:
            _get_win_worker().release(int(handle))
        except Exception:
            pass
    elif backend == "unix":
        try:
            handle.close()
        except Exception:
            pass
    elif backend == "file":
        try:
            import fcntl  # type: ignore[import-not-found]

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass


def try_acquire_gpu_lock(
    gpu: int | str | Any = 0,
    *,
    owner: str = "celeris",
    label: str = "",
) -> tuple[bool, str, dict[str, Any]]:
    key = gpu_lock_key(gpu)
    if gpu_lock_disabled():
        return True, key, {}

    with _LOCK_GUARD:
        cur = _LOCAL_HELD.get(key)
        if cur is not None:
            cur["refcount"] = int(cur["refcount"]) + 1
            return True, key, {}
        if parent_holds_gpu_lock(key):
            _LOCAL_HELD[key] = {"backend": "env", "handle": None, "refcount": 1}
            return True, key, {}

    ok, backend, handle, abandoned = _os_try_acquire(key, poll_ms=0)
    if not ok:
        return False, key, read_gpu_lock_owner(key)

    with _LOCK_GUARD:
        if key in _LOCAL_HELD:
            _os_release(backend, handle)
            _LOCAL_HELD[key]["refcount"] = int(_LOCAL_HELD[key]["refcount"]) + 1
            return True, key, {}
        _LOCAL_HELD[key] = {"backend": backend, "handle": handle, "refcount": 1}
    _write_owner_meta(key, owner=owner, label=label)
    if abandoned:
        print(
            f"[GPU-LOCK] Recovered abandoned OS kernel lock for {key} from a previously crashed/killed process.",
            file=sys.stderr,
            flush=True,
        )
    return True, key, {}


def acquire_gpu_lock(
    gpu: int | str | Any = 0,
    *,
    owner: str = "celeris",
    label: str = "",
    timeout_s: float | None = None,
    log_interval_s: float = 15.0,
    quiet: bool = False,
) -> str:
    key = gpu_lock_key(gpu)
    if gpu_lock_disabled():
        return key

    eff_timeout = default_gpu_lock_wait_sec(timeout_s)
    ok, key, owner_info = try_acquire_gpu_lock(key, owner=owner, label=label)
    if ok:
        return key

    t0 = time.monotonic()
    last_log = -1e9
    while True:
        waited = time.monotonic() - t0
        if eff_timeout <= 0.0 or waited >= eff_timeout:
            msg = _format_timeout_message(
                key, owner_info=owner_info, waited_s=waited, timeout_s=eff_timeout
            )
            if not quiet:
                print(msg, file=sys.stderr, flush=True)
            raise GPUExclusiveLockTimeoutError(
                msg, gpu_key=key, wait_sec=waited, owner_info=owner_info
            )

        now = time.monotonic()
        if (not quiet) and (now - last_log) >= max(1.0, float(log_interval_s)):
            print(
                _format_wait_message(
                    key, owner_info=owner_info, waited_s=waited, timeout_s=eff_timeout
                ),
                file=sys.stderr,
                flush=True,
            )
            last_log = now

        rem_s = max(0.05, min(0.25, eff_timeout - waited))
        if os.name == "nt":
            ok_w, backend_w, handle_w, abandoned_w = _os_try_acquire(key, poll_ms=int(rem_s * 1000))
            if ok_w:
                with _LOCK_GUARD:
                    if key in _LOCAL_HELD:
                        _os_release(backend_w, handle_w)
                        _LOCAL_HELD[key]["refcount"] = int(_LOCAL_HELD[key]["refcount"]) + 1
                    else:
                        _LOCAL_HELD[key] = {"backend": backend_w, "handle": handle_w, "refcount": 1}
                _write_owner_meta(key, owner=owner, label=label)
                if not quiet:
                    note = " (recovered from crashed previous owner)" if abandoned_w else ""
                    print(
                        f"[GPU-LOCK] Acquired exclusive lock for {key} after waiting {time.monotonic() - t0:.1f}s{note}.",
                        file=sys.stderr,
                        flush=True,
                    )
                return key
            owner_info = read_gpu_lock_owner(key)
        else:
            time.sleep(rem_s)
            ok, key, owner_info = try_acquire_gpu_lock(key, owner=owner, label=label)
            if ok:
                if not quiet:
                    print(
                        f"[GPU-LOCK] Acquired exclusive lock for {key} after waiting {time.monotonic() - t0:.1f}s.",
                        file=sys.stderr,
                        flush=True,
                    )
                return key


def release_gpu_lock(gpu: int | str | Any = 0) -> None:
    key = gpu_lock_key(gpu)
    to_release: tuple[str, Any] | None = None
    with _LOCK_GUARD:
        cur = _LOCAL_HELD.get(key)
        if cur is None:
            return
        cur["refcount"] = int(cur["refcount"]) - 1
        if cur["refcount"] > 0:
            return
        _LOCAL_HELD.pop(key, None)
        if cur["backend"] != "env":
            to_release = (str(cur["backend"]), cur["handle"])
    if to_release is not None:
        _clear_owner_meta(key)
        _os_release(to_release[0], to_release[1])


def _release_all_at_exit() -> None:
    with _LOCK_GUARD:
        items = list(_LOCAL_HELD.items())
        _LOCAL_HELD.clear()
    for key, cur in items:
        if cur.get("backend") != "env":
            _clear_owner_meta(key)
            _os_release(str(cur.get("backend")), cur.get("handle"))


atexit.register(_release_all_at_exit)


class GPUExclusiveLock:
    """RAII context manager for machine-wide OS-kernel exclusive GPU locking."""

    def __init__(
        self,
        gpu: int | str | Any = 0,
        *,
        owner: str = "celeris",
        label: str = "",
        timeout_s: float | None = None,
        quiet: bool = False,
    ) -> None:
        self.gpu = gpu
        self.key = gpu_lock_key(gpu)
        self.owner = owner
        self.label = label
        self.timeout_s = timeout_s
        self.quiet = quiet
        self._acquired = False

    def acquire(self) -> str:
        if not self._acquired:
            self.key = acquire_gpu_lock(
                self.gpu,
                owner=self.owner,
                label=self.label,
                timeout_s=self.timeout_s,
                quiet=self.quiet,
            )
            self._acquired = True
        return self.key

    def release(self) -> None:
        if self._acquired:
            self._acquired = False
            release_gpu_lock(self.key)

    def __enter__(self) -> "GPUExclusiveLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def gpu_exclusive_lock(
    gpu: int | str | Any = 0,
    *,
    owner: str = "celeris",
    label: str = "",
    timeout_s: float | None = None,
    quiet: bool = False,
) -> GPUExclusiveLock:
    return GPUExclusiveLock(gpu, owner=owner, label=label, timeout_s=timeout_s, quiet=quiet)


__all__ = [
    "DEFAULT_GPU_LOCK_WAIT_SEC",
    "GPUExclusiveLock",
    "GPUExclusiveLockTimeoutError",
    "GPU_LOCK_DISABLE_ENV",
    "GPU_LOCK_HELD_ENV",
    "GPU_LOCK_WAIT_ENV",
    "acquire_gpu_lock",
    "default_gpu_lock_wait_sec",
    "gpu_exclusive_lock",
    "gpu_lock_disabled",
    "gpu_lock_key",
    "parent_holds_gpu_lock",
    "read_gpu_lock_owner",
    "release_gpu_lock",
    "try_acquire_gpu_lock",
]
