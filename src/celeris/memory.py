"""Engine-as-GC Memory Arena, Pythonic Managed Caches, and RAII Resource Scopes.

Eliminates manual memory management (`OrderedDict` byte bookkeeping, manual `del`, manual
`try/finally` hook cleanup, and uncoordinated multi-arm CPU RAM spikes) with three primitives:

  1. **`GlobalMemoryArena`** (`get_memory_arena()`):
     Process-wide host-RAM governor that auto-sizes continuously from live OS/cgroup available
     RAM (zero hardcoded hardware tiers). Every `ManagedLRUCache`, `HybridPrefixCache`, and
     `StepSnapshotLease` registers with the Arena so memory pressure from ANY arm or decode step
     automatically triggers global LRU garbage collection across ALL caches before Host RAM fills.
  2. **`ManagedLRUCache`** (Pythonic `MutableMapping` / `dict`-like API):
     Users simply write `cache[k] = val` and `cache.get(k)` — never manual `.to("cpu", copy=True)`,
     never manual byte counters, never `move_to_end` `KeyError` races. Transparently offloads
     tensors/caches to CPU, accounts exact bytes, and participates in global Arena GC.
  3. **`HookPatchScope` & `StepSnapshotLease`** (Deterministic `with` RAII + Leak Sentinel):
     Binds forward hooks, attribute monkey-patches, and multi-GB recurrent snapshots strictly to
     lexical `with` blocks with LIFO teardown on normal exit, OOM, or exception. Includes a
     `__del__` leak sentinel (`[LEAK_GUARD]`, strict under `CELERIS_STRICT_LEAK_GUARD=1`) so
     forgotten cleanup is caught immediately on small local models during unit tests.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, MutableMapping
from contextlib import ExitStack
import ctypes
import gc
import os
import sys
import threading
import time
from typing import Any, Callable, Sequence
import warnings
import weakref

from celeris.state_tree import cache_nbytes, is_fla_cache_obj

try:
    import torch as _torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _torch = None  # type: ignore[assignment]


def _strict_leak_guard_enabled() -> bool:
    return os.environ.get("CELERIS_STRICT_LEAK_GUARD", "").strip().lower() in ("1", "true", "yes")


def _emit_leak_warning(msg: str) -> None:
    if _strict_leak_guard_enabled():
        warnings.warn(f"[LEAK_GUARD] {msg}", ResourceWarning, stacklevel=3)
    else:
        try:
            print(f"[celeris][LEAK_GUARD] {msg}", file=sys.stderr, flush=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Cross-Platform Live Host RAM Telemetry (Zero Hardcoded Hardware Tiers)
# ---------------------------------------------------------------------------


def _read_int_file(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read().strip()
        if not raw or raw == "max":
            return None
        return int(raw)
    except (OSError, ValueError):
        return None


def _read_kv_file(path: str) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                parts = ln.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


_LIBC_MALLOC_TRIM: Any = None
_LIBC_MALLOC_TRIM_PROBED = False
_WIN_HEAPMIN: Any = None
_WIN_HEAPMIN_PROBED = False


def trim_host_memory(*, trim_working_set: bool = True) -> bool:
    """Reclaim freed Host RAM back to the OS on BOTH Linux and Windows (plus PyArrow pool).

    - Releases unused `pyarrow` memory pool buffers if `pyarrow` / HF `datasets` is already loaded.
    - Linux: invokes `glibc` `malloc_trim(0)`.
    - Windows: invokes UCRT `_heapmin()` and optionally `SetProcessWorkingSetSize(-1, -1)` so
      freed model/dataset/cache pages leave Working Set instead of starving a 32 GB laptop.
    """
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_PROBED, _WIN_HEAPMIN, _WIN_HEAPMIN_PROBED
    trimmed = False
    pa = sys.modules.get("pyarrow")
    if pa is not None:
        try:
            pool_fn = getattr(pa, "default_memory_pool", None)
            if callable(pool_fn):
                pool_fn().release_unused()
                trimmed = True
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        if not _LIBC_MALLOC_TRIM_PROBED:
            _LIBC_MALLOC_TRIM_PROBED = True
            try:
                libc = ctypes.CDLL("libc.so.6")
                fn = getattr(libc, "malloc_trim", None)
                if fn is not None:
                    fn.argtypes = [ctypes.c_size_t]
                    fn.restype = ctypes.c_int
                    _LIBC_MALLOC_TRIM = fn
            except Exception:
                _LIBC_MALLOC_TRIM = None
        if _LIBC_MALLOC_TRIM is not None:
            try:
                if _LIBC_MALLOC_TRIM(0):
                    trimmed = True
            except Exception:
                pass
        return trimmed
    if os.name == "nt":
        if not _WIN_HEAPMIN_PROBED:
            _WIN_HEAPMIN_PROBED = True
            for dll_name in ("ucrtbase", "msvcrt"):
                try:
                    crt = ctypes.CDLL(dll_name)
                    fn = getattr(crt, "_heapmin", None)
                    if fn is not None:
                        fn.restype = ctypes.c_int
                        _WIN_HEAPMIN = fn
                        break
                except Exception:
                    continue
        if _WIN_HEAPMIN is not None:
            try:
                if _WIN_HEAPMIN() == 0:
                    trimmed = True
            except Exception:
                pass
        if trim_working_set:
            try:
                k32 = ctypes.windll.kernel32
                h_proc = k32.GetCurrentProcess()
                sz_neg1 = ctypes.c_size_t(-1)
                if k32.SetProcessWorkingSetSize(h_proc, sz_neg1, sz_neg1):
                    trimmed = True
            except Exception:
                pass
        return trimmed
    return trimmed


def host_ram_stats_bytes() -> tuple[int, int]:
    """Return `(total_bytes, avail_bytes)` respecting Linux cgroup v1/v2 and Windows memory limits."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys), int(st.ullAvailPhys)
        except Exception:
            return 0, 0
        return 0, 0

    host_total = 0
    host_avail = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            mem_free = mem_cached = mem_buffers = mem_avail = None
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    host_total = int(ln.split()[1]) * 1024
                elif ln.startswith("MemAvailable:"):
                    mem_avail = int(ln.split()[1]) * 1024
                elif ln.startswith("MemFree:"):
                    mem_free = int(ln.split()[1]) * 1024
                elif ln.startswith("Cached:"):
                    mem_cached = int(ln.split()[1]) * 1024
                elif ln.startswith("Buffers:"):
                    mem_buffers = int(ln.split()[1]) * 1024
            if mem_avail is not None:
                host_avail = mem_avail
            elif mem_free is not None:
                host_avail = mem_free + (mem_cached or 0) + (mem_buffers or 0)
    except (OSError, ValueError):
        pass

    cg_total: int | None = None
    cg_avail: int | None = None
    v2_dirs = ["/sys/fs/cgroup"]
    v1_dirs = ["/sys/fs/cgroup/memory"]
    try:
        with open("/proc/self/cgroup", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                parts = ln.strip().split(":", 2)
                if len(parts) != 3:
                    continue
                if parts[0] == "0" and parts[2].startswith("/"):
                    rel = parts[2].strip("/")
                    while rel:
                        v2_dirs.append(os.path.join("/sys/fs/cgroup", rel))
                        rel = os.path.dirname(rel)
                elif "memory" in parts[1].split(",") and parts[2].startswith("/"):
                    sub = parts[2].strip("/")
                    if sub:
                        v1_dirs.insert(0, os.path.join("/sys/fs/cgroup/memory", sub))
    except OSError:
        pass

    v2_totals: list[int] = []
    v2_avails: list[int] = []
    for d2 in v2_dirs:
        v2_max = _read_int_file(os.path.join(d2, "memory.max"))
        v2_cur = _read_int_file(os.path.join(d2, "memory.current"))
        if v2_max is not None and v2_cur is not None and 0 < v2_max < (1 << 55):
            stat = _read_kv_file(os.path.join(d2, "memory.stat"))
            reclaim = int(stat.get("inactive_file", 0)) + int(stat.get("slab_reclaimable", 0))
            eff_used = max(0, v2_cur - reclaim)
            v2_totals.append(int(v2_max))
            v2_avails.append(max(0, int(v2_max) - eff_used))
    if v2_totals:
        cg_total = min(v2_totals)
        cg_avail = min(v2_avails)
    else:
        for d1 in v1_dirs:
            v1_max = _read_int_file(os.path.join(d1, "memory.limit_in_bytes"))
            v1_cur = _read_int_file(os.path.join(d1, "memory.usage_in_bytes"))
            if v1_max is not None and v1_cur is not None and 0 < v1_max < (1 << 55):
                stat = _read_kv_file(os.path.join(d1, "memory.stat"))
                reclaim = int(stat.get("total_inactive_file", stat.get("inactive_file", 0)))
                eff_used = max(0, v1_cur - reclaim)
                cg_total = int(v1_max)
                cg_avail = max(0, int(v1_max) - eff_used)
                break

    tot_cands = [x for x in (host_total, cg_total) if x and x > 0]
    avail_cands = [x for x in (host_avail, cg_avail) if x is not None and x >= 0]
    return (min(tot_cands) if tot_cands else 0), (min(avail_cands) if avail_cands else 0)


# ---------------------------------------------------------------------------
# Recursive Tensor/Cache Byte Accounting & Transparent CPU Offloading
# ---------------------------------------------------------------------------


def _is_cache_container(obj: Any) -> bool:
    if obj is None:
        return False
    if is_fla_cache_obj(obj):
        return True
    if hasattr(obj, "layers") and isinstance(getattr(obj, "layers", None), (list, tuple)):
        return True
    if hasattr(obj, "key_cache") and hasattr(obj, "value_cache"):
        return True
    if hasattr(obj, "conv_states") and hasattr(obj, "ssm_states"):
        return True
    return False


def estimate_obj_nbytes(obj: Any) -> int:
    """Recursively compute exact tensor/cache byte footprint (deduplicating aliased storages)."""
    torch = _torch
    if torch is None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            torch = None

    seen_objs: set[int] = set()
    seen_ptrs: set[tuple[str, int, int]] = set()
    total = 0

    def _walk(val: Any) -> None:
        nonlocal total
        if val is None:
            return
        oid = id(val)
        if oid in seen_objs:
            return
        if torch is not None and torch.is_tensor(val):
            seen_objs.add(oid)
            try:
                nb = int(val.numel()) * int(val.element_size())
                if nb <= 0:
                    return
                ptr = int(val.data_ptr())
                key = (str(val.device), ptr, nb)
                if key not in seen_ptrs:
                    seen_ptrs.add(key)
                    total += nb
            except Exception:
                pass
            return
        if _is_cache_container(val):
            seen_objs.add(oid)
            try:
                total += int(cache_nbytes(val))
            except Exception:
                pass
            return
        if isinstance(val, dict):
            seen_objs.add(oid)
            for v in val.values():
                _walk(v)
            return
        if isinstance(val, (list, tuple, set)):
            seen_objs.add(oid)
            for v in val:
                _walk(v)
            return
        if isinstance(val, (bytes, bytearray, memoryview)):
            seen_objs.add(oid)
            total += len(val)

    _walk(obj)
    return int(total)


def offload_to_cpu(obj: Any) -> Any:
    """Recursively offload any GPU tensors or HF/FLA caches inside `obj` to pageable CPU RAM."""
    torch = _torch
    if torch is None:
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return obj

    if obj is None:
        return None
    if torch.is_tensor(obj):
        td = obj.detach()
        if td.device.type == "cpu":
            return td.clone()
        return td.to(device="cpu", copy=True)
    if _is_cache_container(obj):
        from celeris.prefill import _clone_hybrid_cache

        return _clone_hybrid_cache(obj, device="cpu", pin_memory=False)
    if isinstance(obj, dict):
        return {k: offload_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [offload_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(offload_to_cpu(v) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# Process-Wide Automatic GC Memory Arena
# ---------------------------------------------------------------------------


class GlobalMemoryArena:
    """Process-wide Engine-as-GC governor coordinating ALL CPU caches and transient snapshots.

    Instead of letting N arms/caches independently hoard Host RAM until the VM OOM-kills,
    every `ManagedLRUCache`, `HybridPrefixCache`, and `StepSnapshotLease` registers with this
    arena. Under budget or OS RAM pressure, the arena automatically evicts the globally coldest
    LRU entries across all registered caches BEFORE new allocations occur.
    """

    def __init__(
        self,
        *,
        budget_bytes: int | None = None,
        budget_fraction: float = 0.30,
        headroom_fraction: float = 0.15,
        ram_probe: Callable[[], tuple[int, int]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._explicit_budget_bytes: int | None = (
            max(0, int(budget_bytes)) if budget_bytes is not None else None
        )
        self._budget_fraction = max(0.05, min(0.80, float(budget_fraction)))
        self._headroom_fraction = max(0.05, min(0.50, float(headroom_fraction)))
        self._ram_probe = ram_probe or host_ram_stats_bytes
        self._caches: "list[weakref.ReferenceType[Any]]" = []
        self._transient_bytes: int = 0
        self.gc_runs: int = 0
        self.gc_evictions: int = 0
        self.gc_reclaimed_bytes: int = 0

    def set_budget_bytes(self, budget_bytes: int | None) -> None:
        """Override global CPU cache budget in bytes (`None` restores automatic continuous scaling)."""
        with self._lock:
            self._explicit_budget_bytes = (
                max(0, int(budget_bytes)) if budget_bytes is not None else None
            )

    def _effective_limits(self) -> tuple[int, int, int]:
        """Return `(budget_bytes, avail_bytes, min_headroom_bytes)` continuously from live RAM."""
        tot_b, avail_b = self._ram_probe()
        env_mb = os.environ.get("CELERIS_CPU_MEMORY_BUDGET_MB", "").strip()
        if self._explicit_budget_bytes is not None:
            budget = self._explicit_budget_bytes
        elif env_mb:
            try:
                budget = max(64 * 1024 * 1024, int(float(env_mb) * (1024.0 ** 2)))
            except ValueError:
                budget = 4 * (1024 ** 3)
        elif tot_b > 0:
            # Smooth continuous budget bounded by BOTH total RAM (<= 30%) AND live available RAM
            # (<= 35% of currently free RAM, floor 256 MiB) so busy 32 GiB laptops stay lean while
            # high-RAM cloud VMs keep full cache capacity.
            tot_cap = max(512 * 1024 * 1024, int(tot_b * self._budget_fraction))
            if avail_b > 0:
                avail_cap = max(256 * 1024 * 1024, int(avail_b * 0.35))
                budget = min(tot_cap, avail_cap)
            else:
                budget = tot_cap
        else:
            budget = 4 * (1024 ** 3)

        if tot_b > 0:
            min_headroom = max(2 * (1024 ** 3), int(tot_b * self._headroom_fraction))
        else:
            min_headroom = 0
        return int(budget), int(avail_b), int(min_headroom)

    def register_cache(self, cache_obj: Any) -> None:
        with self._lock:
            self._prune_dead_refs()
            for r in self._caches:
                if r() is cache_obj:
                    return
            self._caches.append(weakref.ref(cache_obj))

    def _prune_dead_refs(self) -> list[Any]:
        alive_refs: list[weakref.ReferenceType[Any]] = []
        alive_objs: list[Any] = []
        for r in self._caches:
            obj = r()
            if obj is not None:
                alive_refs.append(r)
                alive_objs.append(obj)
        self._caches = alive_refs
        return alive_objs

    def total_cached_bytes(self) -> int:
        with self._lock:
            objs = self._prune_dead_refs()
            return int(sum(int(getattr(o, "cpu_bytes", 0) or 0) for o in objs))

    def reserve_transient(self, nbytes: int) -> int:
        """Reserve transient CPU memory (e.g. a decode snapshot), triggering GC first if needed."""
        nb = max(0, int(nbytes))
        if nb > 0:
            self.reclaim_for(nb)
        with self._lock:
            self._transient_bytes += nb
        return nb

    def release_transient(self, nbytes: int) -> None:
        nb = max(0, int(nbytes))
        with self._lock:
            self._transient_bytes = max(0, self._transient_bytes - nb)

    def reclaim_for(self, need_bytes: int = 0, *, exclude: Any | None = None) -> int:
        """Run global LRU GC across all registered caches if budget or live OS RAM is tight."""
        nb = max(0, int(need_bytes))
        reclaimed = 0
        with self._lock:
            budget, avail_b, min_headroom = self._effective_limits()
            objs = self._prune_dead_refs()
            if not objs:
                return 0
            cur_cached = sum(int(getattr(o, "cpu_bytes", 0) or 0) for o in objs)
            over_budget = (budget > 0) and ((cur_cached + self._transient_bytes + nb) > budget)
            low_os_ram = (
                self._explicit_budget_bytes is None
                and avail_b > 0
                and min_headroom > 0
                and (avail_b - nb) < min_headroom
            )
            if not (over_budget or low_os_ram):
                return 0

            need_to_free = 0
            if over_budget:
                need_to_free = max(need_to_free, (cur_cached + self._transient_bytes + nb) - budget)
            if low_os_ram:
                need_to_free = max(need_to_free, min_headroom - (avail_b - nb))

            self.gc_runs += 1
            while reclaimed < need_to_free:
                # Pick globally coldest (oldest access timestamp) evictable entry across all caches
                best_obj = None
                best_ts = None
                for o in objs:
                    if o is exclude:
                        continue
                    peek_fn = getattr(o, "_arena_oldest_ts", None)
                    if not callable(peek_fn):
                        continue
                    ts = peek_fn()
                    if ts is None:
                        continue
                    if best_ts is None or ts < best_ts:
                        best_ts = ts
                        best_obj = o
                if best_obj is None:
                    # Also allow evicting from `exclude` (down to 1 entry) if still over budget
                    if exclude is not None and getattr(exclude, "_arena_can_evict_self", lambda: False)():
                        best_obj = exclude
                    else:
                        break
                ev_fn = getattr(best_obj, "_arena_evict_one", None)
                if not callable(ev_fn):
                    break
                freed = int(ev_fn() or 0)
                if freed <= 0:
                    # Entry had 0 tracked bytes; still counts as an eviction so loop terminates cleanly
                    self.gc_evictions += 1
                    continue
                reclaimed += freed
                self.gc_evictions += 1
                self.gc_reclaimed_bytes += freed
        if reclaimed >= 64 * 1024 * 1024:
            trim_host_memory(trim_working_set=False)
        return reclaimed

    def collect(self, *, clear_all: bool = False, include_cuda: bool = False) -> dict[str, int]:
        """Trigger an explicit Arena GC sweep (and optional Python/CUDA allocator flush)."""
        reclaimed = 0
        with self._lock:
            objs = self._prune_dead_refs()
            if clear_all:
                for o in objs:
                    before = int(getattr(o, "cpu_bytes", 0) or 0)
                    clear_fn = getattr(o, "clear", None)
                    if callable(clear_fn):
                        clear_fn()
                    reclaimed += before
                self.gc_runs += 1
                self.gc_reclaimed_bytes += reclaimed
            else:
                reclaimed = self.reclaim_for(0)
        gc.collect()
        trim_host_memory(trim_working_set=bool(clear_all))
        if include_cuda and _torch is not None and _torch.cuda.is_available():
            try:
                _torch.cuda.empty_cache()
            except Exception:
                pass
        return {
            "reclaimed_bytes": int(reclaimed),
            "cached_bytes": self.total_cached_bytes(),
            "transient_bytes": int(self._transient_bytes),
        }

    def stats(self) -> dict[str, int]:
        with self._lock:
            budget, avail_b, min_headroom = self._effective_limits()
            objs = self._prune_dead_refs()
            return {
                "registered_caches": len(objs),
                "cached_bytes": sum(int(getattr(o, "cpu_bytes", 0) or 0) for o in objs),
                "transient_bytes": int(self._transient_bytes),
                "budget_bytes": int(budget),
                "host_avail_bytes": int(avail_b),
                "min_headroom_bytes": int(min_headroom),
                "gc_runs": int(self.gc_runs),
                "gc_evictions": int(self.gc_evictions),
                "gc_reclaimed_bytes": int(self.gc_reclaimed_bytes),
            }


_GLOBAL_MEMORY_ARENA = GlobalMemoryArena()


def get_memory_arena() -> GlobalMemoryArena:
    """Return the process-wide `GlobalMemoryArena` singleton."""
    return _GLOBAL_MEMORY_ARENA


def gc_collect_memory(*, clear_all: bool = False, include_cuda: bool = False) -> dict[str, int]:
    """Run an Arena GC sweep across all managed caches (and optionally flush CUDA cache)."""
    return _GLOBAL_MEMORY_ARENA.collect(clear_all=clear_all, include_cuda=include_cuda)


# ---------------------------------------------------------------------------
# Pythonic GC-Managed LRU Cache (`dict`-like API, Zero Manual Memory Mgmt)
# ---------------------------------------------------------------------------


class ManagedLRUCache(MutableMapping[Any, Any]):
    """Pythonic dict-like LRU cache backed by `GlobalMemoryArena` automatic garbage collection.

    Users interact with it like a normal Python `dict`:
        cache = eng.create_cache("sys_states", max_entries=64)
        cache[k] = state_dict          # auto CPU offload + byte accounting + global GC
        val = cache.get(k)             # atomic LRU refresh; returns None if GC evicted
        vals = cache.get_many(keys)    # atomic batch lookup (None if any key was evicted)
    """

    def __init__(
        self,
        *,
        name: str = "managed_cache",
        max_entries: int = 64,
        max_bytes: int | None = None,
        offload_cpu: bool = True,
        arena: GlobalMemoryArena | None = None,
    ) -> None:
        self.name = str(name)
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(max_bytes)) if max_bytes is not None else 0
        self.offload_cpu = bool(offload_cpu)
        self._arena = arena if arena is not None else get_memory_arena()
        self._entries: "OrderedDict[Any, Any]" = OrderedDict()
        self._entry_bytes: dict[Any, int] = {}
        self._entry_ts: dict[Any, int] = {}
        self._total_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self._arena.register_cache(self)

    @property
    def cpu_bytes(self) -> int:
        return int(self._total_bytes)

    def _arena_oldest_ts(self) -> int | None:
        if not self._entries:
            return None
        oldest_k = next(iter(self._entries))
        return self._entry_ts.get(oldest_k, 0)

    def _arena_can_evict_self(self) -> bool:
        return len(self._entries) > 1

    def _arena_evict_one(self) -> int:
        if not self._entries:
            return 0
        ev_k, _ = self._entries.popitem(last=False)
        ev_b = int(self._entry_bytes.pop(ev_k, 0))
        self._entry_ts.pop(ev_k, None)
        self._total_bytes = max(0, self._total_bytes - ev_b)
        self.evictions += 1
        return ev_b

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __getitem__(self, key: Any) -> Any:
        val = self._entries[key]
        self._entries.move_to_end(key)
        self._entry_ts[key] = time.monotonic_ns()
        self.hits += 1
        return val

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self._entries:
            self.misses += 1
            return default
        return self[key]

    def get_many(self, keys: Sequence[Any]) -> list[Any] | None:
        """Atomically fetch all `keys` (refreshing LRU order) or return `None` if ANY was evicted."""
        for k in keys:
            if k not in self._entries:
                self.misses += len(keys)
                return None
        out: list[Any] = []
        now_ns = time.monotonic_ns()
        for k in keys:
            self._entries.move_to_end(k)
            self._entry_ts[k] = now_ns
            out.append(self._entries[k])
        self.hits += len(keys)
        return out

    def __setitem__(self, key: Any, value: Any) -> None:
        stored = offload_to_cpu(value) if self.offload_cpu else value
        est_b = estimate_obj_nbytes(stored)
        old_b = int(self._entry_bytes.pop(key, 0))
        self._total_bytes = max(0, self._total_bytes - old_b)
        self._entry_ts.pop(key, None)

        # Ask GlobalMemoryArena to reclaim cold entries across ALL caches before storing!
        if est_b > 0:
            self._arena.reclaim_for(est_b, exclude=self)

        self._entries[key] = stored
        self._entry_bytes[key] = est_b
        self._entry_ts[key] = time.monotonic_ns()
        self._total_bytes += est_b
        self._entries.move_to_end(key)

        while len(self._entries) > self.max_entries or (
            self.max_bytes > 0 and len(self._entries) > 1 and self._total_bytes > self.max_bytes
        ):
            self._arena_evict_one()

    def __delitem__(self, key: Any) -> None:
        del self._entries[key]
        old_b = int(self._entry_bytes.pop(key, 0))
        self._entry_ts.pop(key, None)
        self._total_bytes = max(0, self._total_bytes - old_b)

    def clear(self) -> None:
        self._entries.clear()
        self._entry_bytes.clear()
        self._entry_ts.clear()
        self._total_bytes = 0


# ---------------------------------------------------------------------------
# Pythonic RAII Scope for Forward Hooks & Attribute Monkey-Patches
# ---------------------------------------------------------------------------


class HookPatchScope:
    """Deterministic `with`-block RAII scope for PyTorch hooks and monkey-patches.

    Guarantees 100% LIFO teardown on normal exit, CUDA OOM, or exception — eliminating manual
    `try/finally` hook removal and preventing hook leaks across arms.
    """

    def __init__(self, label: str = "hook_scope") -> None:
        self.label = str(label)
        self._stack = ExitStack()
        self._count: int = 0
        self._closed: bool = False

    def forward_hook(self, module: Any, hook_fn: Callable[..., Any]) -> Any:
        """Register a `forward_hook` on `module` and automatically remove it on scope exit."""
        if self._closed:
            raise RuntimeError(f"HookPatchScope({self.label!r}) is already closed")
        handle = module.register_forward_hook(hook_fn)
        self._stack.callback(handle.remove)
        self._count += 1
        return handle

    def forward_pre_hook(self, module: Any, hook_fn: Callable[..., Any], *, with_kwargs: bool = False) -> Any:
        """Register a `forward_pre_hook` on `module` and automatically remove it on scope exit."""
        if self._closed:
            raise RuntimeError(f"HookPatchScope({self.label!r}) is already closed")
        if with_kwargs:
            handle = module.register_forward_pre_hook(hook_fn, with_kwargs=True)
        else:
            handle = module.register_forward_pre_hook(hook_fn)
        self._stack.callback(handle.remove)
        self._count += 1
        return handle

    def patch_attr(self, obj: Any, attr: str, new_value: Any) -> Any:
        """Temporarily replace `getattr(obj, attr)` and restore the exact original on scope exit."""
        if self._closed:
            raise RuntimeError(f"HookPatchScope({self.label!r}) is already closed")
        _sentinel = object()
        had_in_dict = isinstance(getattr(obj, "__dict__", None), dict) and attr in obj.__dict__
        orig = obj.__dict__[attr] if had_in_dict else getattr(obj, attr, _sentinel)
        setattr(obj, attr, new_value)

        def _restore() -> None:
            try:
                if orig is _sentinel:
                    delattr(obj, attr)
                elif not had_in_dict and isinstance(getattr(obj, "__dict__", None), dict) and attr in obj.__dict__:
                    del obj.__dict__[attr]
                else:
                    setattr(obj, attr, orig)
            except Exception:
                pass

        self._stack.callback(_restore)
        self._count += 1
        return orig

    def callback(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Register an arbitrary LIFO cleanup callback on scope exit."""
        if self._closed:
            raise RuntimeError(f"HookPatchScope({self.label!r}) is already closed")
        self._stack.callback(fn, *args, **kwargs)
        self._count += 1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()

    def __enter__(self) -> "HookPatchScope":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if not self._closed and self._count > 0:
            _emit_leak_warning(
                f"HookPatchScope({self.label!r}) garbage-collected with {self._count} active hook/patch(es)! "
                "Always use `with HookPatchScope(...) as scope:`."
            )
            try:
                self.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Engine-Internal RAII Lease for Decode Step Snapshots (+ Leak Sentinel)
# ---------------------------------------------------------------------------


class StepSnapshotLease:
    """Lexically-scoped RAII lease for single-step decode KV/recurrent rollback snapshots.

    Replaces manual `step_snapshot = None` / closure cleanup with deterministic `__exit__`:
      - Automatically reserves transient CPU snapshot bytes with `GlobalMemoryArena` (triggering
        global LRU GC across caches BEFORE allocating a giant CPU snapshot).
      - Exposes `lease.rollback` tagged with `_celeris_has_rec_snap` so lower layers (`StepExecutor`)
        never take a redundant 2nd recurrent snapshot.
      - Deterministically drops every snapshot tensor reference & releases transient bytes on
        `__exit__` (whether normal return, CUDA OOM, downgrade, or exception).
      - Includes a `__del__` leak sentinel catching any forgotten `with` / `release()`.
    """

    __slots__ = (
        "_restore_fn",
        "_snapshot",
        "_has_rec_snap",
        "_reserved_bytes",
        "_arena",
        "_released",
        "rollback",
    )

    def __init__(
        self,
        *,
        restore_fn: Callable[[Any], None] | None,
        snapshot: Any,
        has_rec_snap: bool = False,
        cpu_bytes: int = 0,
        arena: GlobalMemoryArena | None = None,
    ) -> None:
        self._restore_fn = restore_fn
        self._snapshot = snapshot
        self._has_rec_snap = bool(has_rec_snap)
        self._arena = arena if arena is not None else get_memory_arena()
        self._reserved_bytes = (
            self._arena.reserve_transient(int(cpu_bytes)) if int(cpu_bytes) > 0 else 0
        )
        self._released = False

        def _rollback() -> None:
            if not self._released and self._restore_fn is not None and self._snapshot is not None:
                self._restore_fn(self._snapshot)

        _rollback._celeris_has_rec_snap = self._has_rec_snap  # type: ignore[attr-defined]
        self.rollback = _rollback

    @property
    def snapshot(self) -> Any:
        return self._snapshot

    @property
    def has_rec_snap(self) -> bool:
        return self._has_rec_snap

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._snapshot = None
        self._restore_fn = None
        if self._reserved_bytes > 0:
            self._arena.release_transient(self._reserved_bytes)
            self._reserved_bytes = 0

    def __enter__(self) -> "StepSnapshotLease":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()

    def __del__(self) -> None:
        if not self._released and self._snapshot is not None:
            _emit_leak_warning(
                "StepSnapshotLease garbage-collected without exiting `with` block / calling `.release()`!"
            )
            try:
                self.release()
            except Exception:
                pass


__all__ = [
    "GlobalMemoryArena",
    "HookPatchScope",
    "ManagedLRUCache",
    "StepSnapshotLease",
    "estimate_obj_nbytes",
    "gc_collect_memory",
    "get_memory_arena",
    "host_ram_stats_bytes",
    "offload_to_cpu",
    "trim_host_memory",
]
