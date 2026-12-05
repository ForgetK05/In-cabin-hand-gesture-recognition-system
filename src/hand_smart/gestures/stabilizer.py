"""Sliding-window majority voting, hold confirmation, and anti-repeat lock."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass


@dataclass
class StabilizerSnapshot:
    voted_action: str
    pending_action: str | None
    hold_progress: float
    is_locked: bool
    triggered_action: str | None = None


class GestureStabilizer:
    """Stabilizes per-frame gesture actions with vote window, hold duration, and release unlock."""

    def __init__(
        self,
        *,
        vote_window: int = 5,
        hold_duration: float = 0.80,
        release_duration: float = 0.35,
    ) -> None:
        self.vote_window = max(1, int(vote_window))
        self.hold_duration = max(0.05, float(hold_duration))
        self.release_duration = max(0.05, float(release_duration))

        self.vote_buffer: deque[str] = deque(maxlen=self.vote_window)
        self.pending_action: str | None = None
        self.hold_start_time: float | None = None
        self.hold_progress: float = 0.0
        self.locked_action: str | None = None
        self.release_start_time: float | None = None

    def reconfigure(
        self,
        *,
        vote_window: int | None = None,
        hold_duration: float | None = None,
        release_duration: float | None = None,
    ) -> None:
        if vote_window is not None and int(vote_window) != self.vote_window:
            self.vote_window = max(1, int(vote_window))
            self.vote_buffer = deque(self.vote_buffer, maxlen=self.vote_window)
        if hold_duration is not None:
            self.hold_duration = max(0.05, float(hold_duration))
        if release_duration is not None:
            self.release_duration = max(0.05, float(release_duration))

    def reset(self) -> None:
        self.vote_buffer.clear()
        self.pending_action = None
        self.hold_start_time = None
        self.hold_progress = 0.0
        self.locked_action = None
        self.release_start_time = None

    def update(self, candidate_action: str | None, now: float) -> StabilizerSnapshot:
        normalized = candidate_action if candidate_action else "NO_ACTION"
        self.vote_buffer.append(normalized)

        voted_action = "NO_ACTION"
        if self.vote_buffer:
            top_val, top_cnt = Counter(self.vote_buffer).most_common(1)[0]
            min_votes = max(1, (len(self.vote_buffer) + 1) // 2)
            if top_cnt >= min_votes:
                voted_action = top_val

        triggered_action: str | None = None
        if voted_action != "NO_ACTION":
            self.release_start_time = None
            if self.locked_action == voted_action:
                self.pending_action = voted_action
                self.hold_progress = 1.0
            else:
                if self.pending_action != voted_action:
                    self.pending_action = voted_action
                    self.hold_start_time = now
                elapsed = max(0.0, now - (self.hold_start_time if self.hold_start_time is not None else now))
                self.hold_progress = min(1.0, elapsed / self.hold_duration)
                if elapsed >= self.hold_duration:
                    triggered_action = voted_action
                    self.locked_action = voted_action
                    self.hold_progress = 1.0
        else:
            self.pending_action = None
            self.hold_start_time = None
            self.hold_progress = 0.0
            if self.locked_action is not None:
                if self.release_start_time is None:
                    self.release_start_time = now
                elif now - self.release_start_time >= self.release_duration:
                    self.locked_action = None
                    self.release_start_time = None

        is_locked = self.locked_action is not None and self.locked_action == self.pending_action
        return StabilizerSnapshot(
            voted_action=voted_action,
            pending_action=self.pending_action,
            hold_progress=self.hold_progress,
            is_locked=is_locked,
            triggered_action=triggered_action,
        )
