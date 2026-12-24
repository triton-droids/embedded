"""Notice when the system clock is set, and correct image stamps that still use the old time.

The K1 boots with its clock behind and sets it about three minutes later, by 1478 s once
(2026-12-24). Its camera went on stamping images with the old time for over 20 s, so every image
looked stale and the ball was lost although it was in plain view.
"""
import threading
import time


class ClockStep:
    MIN_STEP_S = 0.2       # Between two polls; NTP's gradual correction is far slower.
    MAX_READ_S = 0.002     # Clocks read further apart than this say nothing about a step.

    def __init__(self, wall=time.time, mono=time.monotonic):
        self._wall, self._mono = wall, mono
        self._lock = threading.Lock()
        self._offset = None
        self._lag = 0.0    # What the camera's stamps may still be missing.

    def poll(self) -> float:
        """Seconds the system clock was set by since the last poll, or 0."""
        with self._lock:
            before, wall, after = self._mono(), self._wall(), self._mono()
            if after - before > self.MAX_READ_S:
                return 0.0
            offset = wall - before
            step = 0.0 if self._offset is None else offset - self._offset
            self._offset = offset
            if abs(step) < self.MIN_STEP_S:
                return 0.0
            self._lag += step
            return step

    def correction(self, age_s: float, max_age_s: float, future_tolerance_s: float) -> float:
        """Seconds to add to the stamp of an image that looks age_s old.

        Not zero only if the image is fresh once the observed step is taken off its age: an image
        that is old for any other reason stays old. The first image with a fresh stamp of its own
        shows that the camera has followed, and ends the correction."""
        with self._lock:
            if self._lag == 0.0:
                return 0.0
            if -future_tolerance_s <= age_s <= max_age_s:
                self._lag = 0.0
            elif -future_tolerance_s <= age_s - self._lag <= max_age_s:
                return self._lag
            return 0.0
