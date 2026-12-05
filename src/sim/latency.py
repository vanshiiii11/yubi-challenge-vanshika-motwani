"""Deterministic priority-queue event scheduler and latency sampler."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.sim.config import LatencyConfig


@dataclass(order=True, slots=True)
class SimEvent:
    """Scheduled event ordered strictly by (timestamp, sequence_id)."""

    timestamp: float
    sequence_id: int
    event_type: str
    payload: Any


class EventQueue:
    """Min-heap event queue with deterministic FIFO tie-breaking."""

    def __init__(self) -> None:
        self._heap: list[SimEvent] = []
        self._seq: int = 0

    def push(self, timestamp: float, event_type: str, payload: Any = None) -> None:
        """Schedule a new event at ``timestamp``."""
        self._seq += 1
        heapq.heappush(self._heap, SimEvent(timestamp, self._seq, event_type, payload))

    def pop(self) -> SimEvent:
        """Pop the earliest event."""
        return heapq.heappop(self._heap)

    def empty(self) -> bool:
        """Return True when no pending events remain."""
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)


class LatencyModel:
    """Deterministic feed and order-entry latency model."""

    def __init__(self, config: LatencyConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng

    def sample_agent_delay(self) -> float:
        """Sample agent-to-exchange transmission delay in seconds."""
        base = self.config.agent_latency_sec
        if self.config.latency_jitter_sec <= 0.0:
            return base
        jitter = float(self.rng.uniform(0.0, self.config.latency_jitter_sec))
        return max(0.0, base + jitter)

    def sample_feed_delay(self) -> float:
        """Sample exchange-to-agent market data feed delay in seconds."""
        return self.config.feed_latency_sec
