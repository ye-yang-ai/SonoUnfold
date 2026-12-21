"""Shared derivations for P3 key-frame trigger policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class HighInformationInterval:
    """A contiguous high-area interval anchored at the earliest global maximum."""

    event_start_frame: int
    anchor_frame: int
    event_end_frame: int
    maximum_area: int
    threshold_numerator: int
    threshold_denominator: int

    def as_dict(self) -> dict[str, int]:
        return {
            "event_start_frame": self.event_start_frame,
            "anchor_frame": self.anchor_frame,
            "event_end_frame": self.event_end_frame,
            "maximum_area": self.maximum_area,
            "threshold_numerator": self.threshold_numerator,
            "threshold_denominator": self.threshold_denominator,
        }


def derive_high_information_interval(
    samples: Iterable[tuple[int, int | None]],
    *,
    threshold_numerator: int = 9,
    threshold_denominator: int = 10,
) -> HighInformationInterval | None:
    """Return the maximal qualifying run around the earliest maximum.

    ``None`` areas represent missing or ineligible frames and break continuity.
    Zero-area frames are valid inputs but cannot anchor or enter the interval.
    """

    if threshold_numerator <= 0 or threshold_denominator <= 0:
        raise ValueError("P3 area threshold terms must be positive")
    if threshold_numerator > threshold_denominator:
        raise ValueError("P3 area threshold cannot exceed the maximum area")

    by_frame: dict[int, int | None] = {}
    for frame, area in samples:
        if frame < 0:
            raise ValueError("P3 frame indices must be non-negative")
        if frame in by_frame:
            raise ValueError(f"Duplicate P3 area sample for frame {frame}")
        if area is not None and area < 0:
            raise ValueError("P3 areas must be non-negative")
        by_frame[frame] = area

    positive = [(frame, area) for frame, area in by_frame.items() if area is not None and area > 0]
    if not positive:
        return None

    maximum = max(area for _, area in positive)
    anchor = min(frame for frame, area in positive if area == maximum)

    def qualifies(frame: int) -> bool:
        area = by_frame.get(frame)
        return area is not None and area > 0 and threshold_denominator * area >= threshold_numerator * maximum

    start = anchor
    while qualifies(start - 1):
        start -= 1
    end = anchor
    while qualifies(end + 1):
        end += 1

    return HighInformationInterval(
        event_start_frame=start,
        anchor_frame=anchor,
        event_end_frame=end,
        maximum_area=maximum,
        threshold_numerator=threshold_numerator,
        threshold_denominator=threshold_denominator,
    )
