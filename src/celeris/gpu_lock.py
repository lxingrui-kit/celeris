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
DEFAULT_GPU_LOCK_PREEMPT_GRACE_SEC: float = 15.0
GPU_LOCK_HELD_ENV: str = "GPU_EXCLUSIVE_LOCK_HELD"
GPU_LOCK_DISABLE_ENV: str = "GPU_LOCK_DISABLE"
GPU_LOCK_WAIT_ENV: str = "GPU_LOCK_WAIT_SEC"
GPU_LOCK_PREEMPT_ENV: str = "GPU_LOCK_PREEMPT"
GPU_LOCK_ALLOW_PREEMPT_ENV: str = "GPU_LOCK_ALLOW_PREEMPT"
GPU_LOCK_PREEMPT_GRACE_ENV: str = "GPU_LOCK_PREEMPT_GRACE_SEC"

_LOCK_GUARD = threading.RLock()
_LOCAL_HELD: dict[str, dict[str, Any]] = {}


def _early_lock_registry() -> tuple[threading.Lock, dict[str, dict[str, Any]]]:
    """Process-wide zero-coupling handoff registry shared across `celeris` and `velarun`."""
    guard = getattr(sys, "_gpu_exclusive_early_lock_guard", None)
    reg = getattr(sys, "_gpu_exclusive_early_locks", None)
    if guard is None or reg is None:
        with _LOCK_GUARD:
            guard = getattr(sys, "_gpu_exclusive_early_lock_guard", None)
            reg = getattr(sys, "_gpu_exclusive_early_locks", None)
            if guard is None:
                guard = threading.Lock()
                setattr(sys, "_gpu_exclusive_early_lock_guard", guard)
            if reg is None:
                reg = {}
                setattr(sys, "_gpu_exclusive_early_locks", reg)
    return guard, reg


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


class GPUPreemptedError(RuntimeError):
    """Raised when a preemptible GPU lock holder yields cooperatively to a preempting requester."""

    def __init__(
        self,
        message: str,
        *,
        gpu_key: str = "",
        requester_info: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.gpu_key = str(gpu_key)
        self.requester_info = dict(requester_info) if isinstance(requester_info, dict) else {}


def gpu_lock_disabled() -> bool:
    return os.environ.get(GPU_LOCK_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def default_gpu_lock_preempt(override: bool | None = None) -> bool:
    """Whether a waiting task should request preemption (default: False -> polite queue)."""
    if override is not None:
        return bool(override)
    return os.environ.get(GPU_LOCK_PREEMPT_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def default_gpu_lock_allow_preempt(override: bool | None = None) -> bool:
    """Whether a lock holder allows being preempted (default: True -> cooperative yield allowed)."""
    if override is not None:
        return bool(override)
    raw = os.environ.get(GPU_LOCK_ALLOW_PREEMPT_ENV, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def default_gpu_lock_preempt_grace_sec(override: float | None = None) -> float:
    if override is not None:
        return max(0.5, float(override))
    raw = os.environ.get(GPU_LOCK_PREEMPT_GRACE_ENV, "").strip()
    if raw:
        try:
            return max(0.5, float(raw))
        except ValueError:
            pass
    return DEFAULT_GPU_LOCK_PREEMPT_GRACE_SEC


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
        elif s.lower().startswith("gpu_") and len(s) > 4:
            return re.sub(r"[^a-zA-Z0-9_-]", "_", s)[:52]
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


def _preempt_req_path(key: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"gpu_exclusive_{key}.preempt.json")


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


def read_gpu_lock_owner(gpu: int | str | Any = 0) -> dict[str, Any]:
    key = gpu_lock_key(gpu)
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


def _write_owner_meta(key: str, *, owner: str, label: str, allow_preempt: bool = True) -> None:
    p = _owner_meta_path(key)
    doc = {
        "pid": os.getpid(),
        "owner": str(owner or "celeris"),
        "label": str(label or ""),
        "gpu_key": str(key),
        "allow_preempt": bool(allow_preempt),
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


def read_gpu_preempt_request(gpu: int | str | Any = 0) -> dict[str, Any]:
    key = gpu_lock_key(gpu)
    p = _preempt_req_path(key)
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            return {}
        rpid = int(doc.get("requester_pid") or 0)
        if rpid <= 0 or not _pid_is_alive(rpid):
            try:
                os.remove(p)
            except OSError:
                pass
            return {}
        return doc
    except Exception:
        return {}


def clear_gpu_preempt_request(gpu: int | str | Any = 0, *, requester_pid: int | None = None) -> None:
    key = gpu_lock_key(gpu)
    p = _preempt_req_path(key)
    try:
        if requester_pid is not None:
            with open(p, encoding="utf-8") as fh:
                doc = json.load(fh)
            if not (isinstance(doc, dict) and int(doc.get("requester_pid") or 0) == int(requester_pid)):
                return
        os.remove(p)
    except Exception:
        pass


def request_gpu_preempt(
    gpu: int | str | Any = 0,
    *,
    requester_owner: str = "celeris",
    requester_label: str = "",
    owner_info: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    key = gpu_lock_key(gpu)
    info = owner_info if isinstance(owner_info, dict) and owner_info else read_gpu_lock_owner(key)
    if not info:
        return False, "no_owner"
    if info.get("allow_preempt", True) is False:
        return False, "protected"
    tpid = int(info.get("pid") or 0)
    if tpid == os.getpid():
        return False, "self"
    p = _preempt_req_path(key)
    doc = {
        "requester_pid": os.getpid(),
        "owner": str(requester_owner or "celeris"),
        "label": str(requester_label or ""),
        "target_pid": tpid,
        "gpu_key": str(key),
        "requested_at": round(time.time(), 2),
    }
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False)
        os.replace(tmp, p)
        return True, "sent"
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False, "io_error"


def check_gpu_preempt_request(gpu: int | str | Any = 0) -> dict[str, Any] | None:
    key = gpu_lock_key(gpu)
    with _LOCK_GUARD:
        cur = _LOCAL_HELD.get(key)
        if cur is None or cur.get("backend") == "env" or not bool(cur.get("allow_preempt", True)):
            return None
    req = read_gpu_preempt_request(key)
    if not req:
        return None
    rpid = int(req.get("requester_pid") or 0)
    tpid = int(req.get("target_pid") or 0)
    if rpid <= 0 or rpid == os.getpid():
        return None
    if tpid not in (0, os.getpid()):
        return None
    return req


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
    if owner_info.get("allow_preempt") is False:
        bits.append("protected=no-preempt")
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
    allow_preempt: bool | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    key = gpu_lock_key(gpu)
    if gpu_lock_disabled():
        return True, key, {}
    eff_allow_preempt = default_gpu_lock_allow_preempt(allow_preempt)

    e_guard, e_reg = _early_lock_registry()
    with _LOCK_GUARD:
        cur = _LOCAL_HELD.get(key)
        if cur is not None:
            with e_guard:
                claimed_early = e_reg.pop(key, None) is not None
            if not claimed_early:
                cur["refcount"] = int(cur["refcount"]) + 1
            if not eff_allow_preempt:
                cur["allow_preempt"] = False
            elif claimed_early:
                cur["allow_preempt"] = eff_allow_preempt
            if claimed_early:
                _write_owner_meta(key, owner=owner, label=label, allow_preempt=bool(cur["allow_preempt"]))
            return True, key, {}
        with e_guard:
            foreign_early = e_reg.pop(key, None)
        if foreign_early is not None:
            _LOCAL_HELD[key] = {
                "backend": "delegated",
                "handle": foreign_early.get("release_fn"),
                "refcount": 1,
                "allow_preempt": eff_allow_preempt,
            }
            _write_owner_meta(key, owner=owner, label=label, allow_preempt=eff_allow_preempt)
            return True, key, {}
        if parent_holds_gpu_lock(key):
            _LOCAL_HELD[key] = {"backend": "env", "handle": None, "refcount": 1, "allow_preempt": eff_allow_preempt}
            return True, key, {}

    ok, backend, handle, abandoned = _os_try_acquire(key, poll_ms=0)
    if not ok:
        return False, key, read_gpu_lock_owner(key)

    with _LOCK_GUARD:
        if key in _LOCAL_HELD:
            _os_release(backend, handle)
            _LOCAL_HELD[key]["refcount"] = int(_LOCAL_HELD[key]["refcount"]) + 1
            return True, key, {}
        _LOCAL_HELD[key] = {"backend": backend, "handle": handle, "refcount": 1, "allow_preempt": eff_allow_preempt}
    clear_gpu_preempt_request(key, requester_pid=os.getpid())
    _write_owner_meta(key, owner=owner, label=label, allow_preempt=eff_allow_preempt)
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
    preempt: bool | None = None,
    allow_preempt: bool | None = None,
    preempt_grace_s: float | None = None,
) -> str:
    key = gpu_lock_key(gpu)
    if gpu_lock_disabled():
        return key

    eff_timeout = default_gpu_lock_wait_sec(timeout_s)
    eff_preempt = default_gpu_lock_preempt(preempt)
    eff_allow_preempt = default_gpu_lock_allow_preempt(allow_preempt)
    eff_grace = default_gpu_lock_preempt_grace_sec(preempt_grace_s)

    ok, key, owner_info = try_acquire_gpu_lock(key, owner=owner, label=label, allow_preempt=eff_allow_preempt)
    if ok:
        return key

    t0 = time.monotonic()
    last_log = -1e9
    preempt_sent_for_pid: int | None = None
    protected_logged_pid: int | None = None
    try:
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

            if eff_preempt and isinstance(owner_info, dict) and owner_info:
                tpid = int(owner_info.get("pid") or 0)
                if owner_info.get("allow_preempt", True) is False:
                    if (not quiet) and protected_logged_pid != tpid:
                        protected_logged_pid = tpid
                        print(
                            f"[GPU-LOCK] Preemption requested for {key}, but current holder "
                            f"({_format_owner_summary(owner_info)}) explicitly disabled preemption (`allow_preempt=False`). "
                            "Waiting politely in queue...",
                            file=sys.stderr,
                            flush=True,
                        )
                        last_log = time.monotonic()
                elif tpid > 0 and preempt_sent_for_pid != tpid:
                    sent, _rsn = request_gpu_preempt(
                        key,
                        requester_owner=owner,
                        requester_label=label,
                        owner_info=owner_info,
                    )
                    if sent:
                        preempt_sent_for_pid = tpid
                        if not quiet:
                            print(
                                f"[GPU-LOCK][PREEMPT] Requesting cooperative yield of {key} from "
                                f"({_format_owner_summary(owner_info)}) [grace={eff_grace:.0f}s]...",
                                file=sys.stderr,
                                flush=True,
                            )
                        last_log = time.monotonic()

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

            rem_s = max(0.05, min(0.20, eff_timeout - waited))
            if os.name == "nt":
                ok_w, backend_w, handle_w, abandoned_w = _os_try_acquire(key, poll_ms=int(rem_s * 1000))
                if ok_w:
                    with _LOCK_GUARD:
                        if key in _LOCAL_HELD:
                            _os_release(backend_w, handle_w)
                            _LOCAL_HELD[key]["refcount"] = int(_LOCAL_HELD[key]["refcount"]) + 1
                        else:
                            _LOCAL_HELD[key] = {
                                "backend": backend_w,
                                "handle": handle_w,
                                "refcount": 1,
                                "allow_preempt": eff_allow_preempt,
                            }
                    clear_gpu_preempt_request(key, requester_pid=os.getpid())
                    _write_owner_meta(key, owner=owner, label=label, allow_preempt=eff_allow_preempt)
                    if not quiet:
                        note = (
                            " (recovered from crashed previous owner)"
                            if abandoned_w
                            else (" (preempted previous holder)" if preempt_sent_for_pid is not None else "")
                        )
                        print(
                            f"[GPU-LOCK] Acquired exclusive lock for {key} after waiting {time.monotonic() - t0:.1f}s{note}.",
                            file=sys.stderr,
                            flush=True,
                        )
                    return key
                owner_info = read_gpu_lock_owner(key)
            else:
                time.sleep(rem_s)
                ok, key, owner_info = try_acquire_gpu_lock(
                    key, owner=owner, label=label, allow_preempt=eff_allow_preempt
                )
                if ok:
                    if not quiet:
                        note = " (preempted previous holder)" if preempt_sent_for_pid is not None else ""
                        print(
                            f"[GPU-LOCK] Acquired exclusive lock for {key} after waiting {time.monotonic() - t0:.1f}s{note}.",
                            file=sys.stderr,
                            flush=True,
                        )
                    return key
    finally:
        if preempt_sent_for_pid is not None:
            clear_gpu_preempt_request(key, requester_pid=os.getpid())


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
        e_guard, e_reg = _early_lock_registry()
        with e_guard:
            e_reg.pop(key, None)
        if cur["backend"] != "env":
            to_release = (str(cur["backend"]), cur["handle"])
    if to_release is not None:
        if to_release[0] == "delegated":
            rel_fn = to_release[1]
            if callable(rel_fn):
                try:
                    rel_fn()
                except Exception:
                    pass
        else:
            _clear_owner_meta(key)
            _os_release(to_release[0], to_release[1])


def acquire_early_gpu_lock(
    gpu: int | str | Any = 0,
    *,
    owner: str = "celeris.from_pretrained",
    label: str = "",
    timeout_s: float | None = None,
    quiet: bool = False,
) -> tuple[str, bool]:
    """Acquire an early process-level GPU lock BEFORE weights/CUDA touch the GPU.

    Returns `(key, acquired_new)`. When `Celeris.__init__` later runs in the same process, it
    claims ownership of this early lock (handoff with `refcount=1`) instead of double-counting,
    so `Celeris.close()` releases the OS mutex immediately on exit or cooperative preemption.
    """
    key = gpu_lock_key(gpu)
    if gpu_lock_disabled() or parent_holds_gpu_lock(key):
        return key, False
    with _LOCK_GUARD:
        if key in _LOCAL_HELD:
            return key, False
    e_guard, e_reg = _early_lock_registry()
    with e_guard:
        if key in e_reg:
            return key, False
    acquire_gpu_lock(key, owner=owner, label=label, timeout_s=timeout_s, quiet=quiet)
    with e_guard:
        e_reg[key] = {"owner": owner, "release_fn": lambda _k=key: release_gpu_lock(_k)}
    return key, True


def release_unclaimed_early_gpu_lock(gpu: int | str | Any = 0) -> bool:
    """Release an early GPU lock ONLY if it has not yet been claimed by a `Celeris` engine."""
    key = gpu_lock_key(gpu)
    e_guard, e_reg = _early_lock_registry()
    with e_guard:
        rec = e_reg.pop(key, None)
    if rec is None:
        return False
    rel_fn = rec.get("release_fn")
    if callable(rel_fn):
        try:
            rel_fn()
            return True
        except Exception:
            return False
    return False


def _release_all_at_exit() -> None:
    with _LOCK_GUARD:
        items = list(_LOCAL_HELD.items())
        _LOCAL_HELD.clear()
    e_guard, e_reg = _early_lock_registry()
    with e_guard:
        e_reg.clear()
    for key, cur in items:
        bk = str(cur.get("backend") or "")
        if bk == "delegated":
            rel_fn = cur.get("handle")
            if callable(rel_fn):
                try:
                    rel_fn()
                except Exception:
                    pass
        elif bk != "env":
            _clear_owner_meta(key)
            _os_release(bk, cur.get("handle"))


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
        preempt: bool | None = None,
        allow_preempt: bool | None = None,
    ) -> None:
        self.gpu = gpu
        self.key = gpu_lock_key(gpu)
        self.owner = owner
        self.label = label
        self.timeout_s = timeout_s
        self.quiet = quiet
        self.preempt = preempt
        self.allow_preempt = allow_preempt
        self._acquired = False

    def acquire(self) -> str:
        if not self._acquired:
            self.key = acquire_gpu_lock(
                self.gpu,
                owner=self.owner,
                label=self.label,
                timeout_s=self.timeout_s,
                quiet=self.quiet,
                preempt=self.preempt,
                allow_preempt=self.allow_preempt,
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
    preempt: bool | None = None,
    allow_preempt: bool | None = None,
) -> GPUExclusiveLock:
    return GPUExclusiveLock(
        gpu,
        owner=owner,
        label=label,
        timeout_s=timeout_s,
        quiet=quiet,
        preempt=preempt,
        allow_preempt=allow_preempt,
    )


__all__ = [
    "DEFAULT_GPU_LOCK_PREEMPT_GRACE_SEC",
    "DEFAULT_GPU_LOCK_WAIT_SEC",
    "GPUExclusiveLock",
    "GPUExclusiveLockTimeoutError",
    "GPUPreemptedError",
    "GPU_LOCK_ALLOW_PREEMPT_ENV",
    "GPU_LOCK_DISABLE_ENV",
    "GPU_LOCK_HELD_ENV",
    "GPU_LOCK_PREEMPT_ENV",
    "GPU_LOCK_PREEMPT_GRACE_ENV",
    "GPU_LOCK_WAIT_ENV",
    "acquire_early_gpu_lock",
    "acquire_gpu_lock",
    "check_gpu_preempt_request",
    "clear_gpu_preempt_request",
    "default_gpu_lock_allow_preempt",
    "default_gpu_lock_preempt",
    "default_gpu_lock_preempt_grace_sec",
    "default_gpu_lock_wait_sec",
    "gpu_exclusive_lock",
    "gpu_lock_disabled",
    "gpu_lock_key",
    "parent_holds_gpu_lock",
    "read_gpu_lock_owner",
    "read_gpu_preempt_request",
    "release_gpu_lock",
    "release_unclaimed_early_gpu_lock",
    "request_gpu_preempt",
    "try_acquire_gpu_lock",
]
