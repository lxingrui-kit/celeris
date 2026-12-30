"""Single Source of Truth for GPU VRAM probing (`celeris.capacity.vram_probe`).

Eliminates scattered raw `torch.cuda.mem_get_info` calls across the engine:
  - Always passes the explicit target `device` (never defaults silently to `cuda:0`).
  - Always honors `VR_VRAM_BUDGET_GB` per-process VRAM quotas when set.
  - Reports both raw CUDA free headroom (`driver_free + cached_free`) and optional
    paged `KVBlockPool` free block bytes in one immutable `VramSnapshot`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable


_GIB = float(1024 ** 3)


def read_process_vram_budget_gib() -> float | None:
    """Read optional per-process VRAM budget cap (GiB) from `VR_VRAM_BUDGET_GB`."""
    raw = os.environ.get("VR_VRAM_BUDGET_GB", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        return val if val > 0.0 else None
    except ValueError:
        return None


def paged_pool_free_bytes(backend: Any | None) -> int:
    """Return free bytes currently pre-allocated inside a `KVBlockPool`, or `0`."""
    if backend is None:
        return 0
    pool = getattr(backend, "block_pool", None)
    if pool is None:
        return 0
    try:
        elem_b = int(pool.dtype.itemsize)
        bytes_per_blk = (
            int(pool.n_layers)
            * int(pool.n_kv_heads)
            * int(pool.block_size)
            * (int(pool.head_dim) + int(pool.v_head_dim))
            * elem_b
        )
        return max(0, int(pool.num_free_blocks) * bytes_per_blk)
    except Exception:
        return 0


def resolve_cuda_device(device: Any = None, fallback_obj: Any = None) -> Any | None:
    """Resolve an explicit CUDA `torch.device` from `device` or `fallback_obj`, returning `None` if non-CUDA."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None

    dev = device
    if dev is None and fallback_obj is not None:
        if hasattr(fallback_obj, "device"):
            dev = getattr(fallback_obj, "device")
        elif hasattr(fallback_obj, "parameters"):
            try:
                dev = next(fallback_obj.parameters()).device
            except StopIteration:
                dev = None
    if dev is None:
        return torch.device("cuda", torch.cuda.current_device())
    tdev = dev if isinstance(dev, torch.device) else torch.device(dev)
    if tdev.type != "cuda":
        return None
    return tdev


@dataclass(frozen=True, slots=True)
class VramSnapshot:
    """Immutable binary-GiB VRAM telemetry snapshot honoring `VR_VRAM_BUDGET_GB`."""

    raw_free_gib: float
    pool_free_gib: float
    total_gib: float
    allocated_gib: float = 0.0
    reserved_gib: float = 0.0
    budget_gib: float | None = None

    @property
    def effective_free_gib(self) -> float:
        return float(self.raw_free_gib + self.pool_free_gib)

    def as_pair_gib(self) -> tuple[float, float, float]:
        """Return `(raw_free_gib, pool_free_gib, total_gib)`."""
        return float(self.raw_free_gib), float(self.pool_free_gib), float(self.total_gib)

    def as_free_total_gib(self, *, include_pool: bool = True) -> tuple[float, float]:
        """Return `(free_gib, total_gib)`."""
        free = self.effective_free_gib if include_pool else float(self.raw_free_gib)
        return free, float(self.total_gib)


class VramProbe:
    """Single Source of Truth for GPU VRAM queries across `celeris`."""

    def __init__(
        self,
        device: Any = None,
        *,
        backend: Any | None = None,
        free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
    ) -> None:
        self.device = device
        self.backend = backend
        self.free_total_fn = free_total_fn

    def query(
        self,
        device: Any = None,
        *,
        backend: Any | None = None,
    ) -> VramSnapshot | None:
        """Query live VRAM on `device` (defaulting to `self.device`), honoring `VR_VRAM_BUDGET_GB`."""
        return self.snapshot(
            device if device is not None else self.device,
            backend=backend if backend is not None else self.backend,
            free_total_fn=self.free_total_fn,
        )

    @staticmethod
    def snapshot(
        device: Any = None,
        *,
        backend: Any | None = None,
        free_total_fn: Callable[[], tuple[float, float] | None] | None = None,
    ) -> VramSnapshot | None:
        """Query a live `VramSnapshot` on explicit `device` honoring `VR_VRAM_BUDGET_GB`."""
        if free_total_fn is not None:
            res = free_total_fn()
            if res is None:
                return None
            raw_f = max(0.0, float(res[0]))
            tot_g = max(0.0, float(res[1]))
            budget_g = read_process_vram_budget_gib()
            if budget_g is not None and budget_g > 0.0:
                tot_g = min(tot_g, budget_g)
                raw_f = min(raw_f, budget_g)
            return VramSnapshot(
                raw_free_gib=raw_f,
                pool_free_gib=0.0,
                total_gib=tot_g,
                budget_gib=budget_g,
            )

        tdev = resolve_cuda_device(device)
        if tdev is None:
            return None
        try:
            import torch  # type: ignore[import-not-found]

            free_b, tot_b = torch.cuda.mem_get_info(tdev)
            alloc_b = int(torch.cuda.memory_allocated(tdev))
            res_b = int(torch.cuda.memory_reserved(tdev))
            cached_free_b = max(0, res_b - alloc_b)
            phys_free_gib = float(int(free_b) + cached_free_b) / _GIB
            phys_tot_gib = float(int(tot_b)) / _GIB
            alloc_gib = float(alloc_b) / _GIB
            res_gib = float(res_b) / _GIB
            pool_free_gib = float(paged_pool_free_bytes(backend)) / _GIB

            budget_gib = read_process_vram_budget_gib()
            if budget_gib is not None and budget_gib > 0.0:
                eff_tot = min(phys_tot_gib, budget_gib)
                eff_raw_free = min(phys_free_gib, max(0.0, budget_gib - alloc_gib))
            else:
                eff_tot = phys_tot_gib
                eff_raw_free = phys_free_gib

            return VramSnapshot(
                raw_free_gib=eff_raw_free,
                pool_free_gib=pool_free_gib,
                total_gib=eff_tot,
                allocated_gib=alloc_gib,
                reserved_gib=res_gib,
                budget_gib=budget_gib,
            )
        except Exception:
            return None


__all__ = [
    "VramProbe",
    "VramSnapshot",
    "paged_pool_free_bytes",
    "read_process_vram_budget_gib",
    "resolve_cuda_device",
]
