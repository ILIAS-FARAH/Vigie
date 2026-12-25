"""Temps sous le seuil EAR et couverture sur une fenêtre en millisecondes."""
from collections import deque

import config


class Observation:
    def __init__(self, window_ms=config.OBSERVATION_WINDOW_MS):
        self.window_ms = window_ms
        self.intervals = deque()
        self.first = self.last = self.state = None
        self.valid = self.closed = 0

    def update(self, now, state):
        """state vaut True (fermé), False (ouvert) ou None (indisponible)."""
        if self.first is None:
            self.first = now
        else:
            dt = now - self.last
            if dt < 0:
                raise ValueError("Horodatages non monotones")
            if 0 < dt <= config.MAX_SAMPLE_GAP_MS and self.state is not None:
                self.intervals.append((self.last, now, self.state))
                self.valid += dt
                self.closed += dt * self.state
        self.last, self.state = now, state
        cutoff = now - self.window_ms
        while self.intervals and self.intervals[0][0] < cutoff:
            start, end, closed = self.intervals.popleft()
            removed = min(end, cutoff) - start
            self.valid -= removed
            self.closed -= removed * closed
            if end > cutoff:
                self.intervals.appendleft((cutoff, end, closed))
        elapsed = min(self.window_ms, now - self.first)
        coverage = self.valid / elapsed if elapsed else 0.
        ratio = self.closed / self.valid if self.valid >= 1000 and coverage >= .60 else None
        return ratio, coverage
