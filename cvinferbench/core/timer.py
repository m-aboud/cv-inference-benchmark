from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(slots=True)
class Measurement:
    elapsed_ms: float


class WallClockTimer:
    """Simple fallback timer used for CPU and CI-safe synthetic runs."""

    def __enter__(self) -> WallClockTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self._end = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (self._end - self._start) * 1000.0


@contextmanager
def cuda_timer_if_available(device: str = "auto") -> Iterator[WallClockTimer]:
    """Use a wall-clock timer while leaving a single hook point for CUDA timing.

    Backends are responsible for calling their framework-specific synchronization before
    the context exits. This avoids importing heavy GPU libraries in the core package.
    """
    with WallClockTimer() as timer:
        yield timer
