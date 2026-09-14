"""
NVML-based GPU-board power sampler.

Implements the nominal 25 Hz power sampling described in Section 8.3 of the
survey. The sampler records (timestamp_s, power_w) pairs during an active
window and computes an idle baseline separately.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pynvml
    _PYNVML_AVAILABLE = True
except ImportError:  # pragma: no cover
    pynvml = None
    _PYNVML_AVAILABLE = False


@dataclass
class PowerTrace:
    """A single power trace: parallel lists of timestamps and power readings."""

    timestamps_s: List[float] = field(default_factory=list)
    power_w: List[float] = field(default_factory=list)

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.timestamps_s), np.asarray(self.power_w)

    def mean_power(self) -> float:
        return float(np.mean(self.power_w)) if self.power_w else float("nan")

    def __len__(self) -> int:
        return len(self.power_w)


class NVMLPowerSampler:
    """Sample GPU board power through NVML at a nominal rate.

    Parameters
    ----------
    device_index : int
        CUDA device index (0-based).
    sampling_hz : float
        Nominal polling rate in Hz (default 25).
    """

    def __init__(self, device_index: int = 0, sampling_hz: float = 25.0):
        if not _PYNVML_AVAILABLE:
            raise RuntimeError(
                "pynvml is not installed. Install with `pip install pynvml`."
            )
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.period_s = 1.0 / float(sampling_hz)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.trace = PowerTrace()
        self._t0: float = 0.0

    def _loop(self) -> None:
        next_t = self._t0
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(next_t - now, self.period_s))
                continue
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)  # milliwatts
                self.trace.timestamps_s.append(now - self._t0)
                self.trace.power_w.append(mw / 1000.0)
            except pynvml.NVMLError as exc:  # pragma: no cover
                logger.warning("NVML read failed: %s", exc)
            next_t += self.period_s

    def start(self) -> None:
        self.trace = PowerTrace()
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> PowerTrace:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.trace

    def measure_idle(self, duration_s: float = 10.0) -> PowerTrace:
        """Measure an idle baseline with the model resident but no forward pass."""
        logger.info("Measuring %.1f s idle baseline...", duration_s)
        self.start()
        time.sleep(duration_s)
        return self.stop()

    def close(self) -> None:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # pragma: no cover
            pass


def gpu_status_string(device_index: int = 0) -> str:
    """Return a one-line GPU status string for the log."""
    if not _PYNVML_AVAILABLE:
        return "pynvml unavailable"
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        drv = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(drv, bytes):
            drv = drv.decode()
        return (f"name={name} driver={drv} "
                f"mem_total_MB={mem.total // (1024 * 1024)} "
                f"mem_used_MB={mem.used // (1024 * 1024)}")
    except Exception as exc:  # pragma: no cover
        return f"gpu_status_error: {exc}"