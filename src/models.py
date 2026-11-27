"""
src/models.py
=============
Shared dataclasses for all inter-component messages.
No I/O here — pure data containers.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Tuple


# ---------------------------------------------------------------------------
# Shared geometry helper
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """Lightweight snapshot of one tracked person for the current frame."""
    track_id: int
    bbox: Tuple[int, int, int, int]      # (x1, y1, x2, y2) pixel-absolute
    centroid: Tuple[int, int]            # (cx, cy)
    class_id: int = 0                   # COCO class (0 = person)


# ---------------------------------------------------------------------------
# CV event types
# ---------------------------------------------------------------------------

@dataclass
class OOSEvent:
    """Out-of-stock shelf-gap detection event."""
    zone:        str
    bbox:        Tuple[float, float, float, float]  # normalised (x, y, w, h) in [0,1]
    confidence:  float
    camera_id:   str
    timestamp:   datetime = field(default_factory=datetime.utcnow)


@dataclass
class FootfallEvent:
    """Single entry or exit crossing event."""
    zone:       str
    direction:  str          # "entry" | "exit"
    track_id:   int
    camera_id:  str
    timestamp:  datetime = field(default_factory=datetime.utcnow)


@dataclass
class DwellRecord:
    """Completed dwell period for one track inside one zone."""
    zone:          str
    track_id:      int
    dwell_seconds: float
    entry_at:      datetime
    exit_at:       datetime


@dataclass
class AssistanceAlert:
    """Customer-needs-help event."""
    track_id:           int
    zone:               str
    reason:             str    # "mobility_aid" | "prolonged_stop" | "raised_hand"
    keypoint_confidence: float
    camera_id:          str
    timestamp:          datetime = field(default_factory=datetime.utcnow)