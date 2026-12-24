"""Zones over a density map, and the surge rule that turns zone counts into alerts.

A scene file (configs/<scene>.yaml) lists zones as polygons in normalized frame
coordinates (0..1, x right, y down). Each zone's count is the sum of the density map
inside it: the map is 1/8 of the model input, so the polygon is rasterized at map
resolution once and reused every frame.

The rule, per zone, all in video time:
  - HIGH   the smoothed count stays at or above `limit` for `hold_s` seconds;
  - SURGE  the smoothed count rises by `rise` people or more within `window_s` seconds
           (a crowd building fast, even while still under the limit);
  - an active alert clears only when the count falls below `limit * clear_ratio` and the
    rise is gone, so a count hovering at the limit doesn't flicker on and off.
Counts are smoothed with an exponential moving average over `smooth_s` seconds, because
a density count wobbles by a few people from frame to frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Zone:
    name: str
    label: str
    polygon: list[list[float]]
    limit: float
    hold_s: float = 3.0
    rise: float | None = None
    window_s: float = 10.0
    clear_ratio: float = 0.85
    area_m2: float | None = None  # optional, for people per square meter
    _mask: np.ndarray | None = field(default=None, repr=False)

    def mask(self, h: int, w: int) -> np.ndarray:
        """Fraction of each map cell inside the polygon (anti-aliased at 4x)."""
        if self._mask is None or self._mask.shape != (h, w):
            s = 4
            pts = np.array([[x * w * s, y * h * s] for x, y in self.polygon], np.int32)
            big = np.zeros((h * s, w * s), np.uint8)
            cv2.fillPoly(big, [pts], 255)
            self._mask = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA) / 255.0
        return self._mask

    def count(self, dmap: np.ndarray) -> float:
        return float((dmap * self.mask(*dmap.shape)).sum())


@dataclass
class Scene:
    name: str
    title: str
    camera: str
    zones: list[Zone]
    smooth_s: float = 1.0
    heat_max: float = 0.25  # people per map cell drawn at full color

    @staticmethod
    def load(path: str | Path) -> "Scene":
        d = yaml.safe_load(Path(path).read_text())
        zones = [Zone(**z) for z in d.pop("zones")]
        return Scene(zones=zones, **d)


@dataclass
class ZoneState:
    count: float = 0.0          # smoothed
    raw: float = 0.0
    state: str = "ok"           # ok | rising | high | surge
    since: float | None = None  # time the count first reached the limit
    alert: str | None = None    # "high" or "surge" while an alert is active
    alert_t: float | None = None
    rise: float = 0.0
    history: deque = field(default_factory=deque)


class SurgeRule:
    """Feed one density map per frame with its video time; get events back."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.st = {z.name: ZoneState() for z in scene.zones}
        self.t_prev: float | None = None

    def update(self, t: float, dmap: np.ndarray) -> list[dict]:
        return self.update_counts(t, {z.name: z.count(dmap) for z in self.scene.zones})

    def update_counts(self, t: float, counts: dict[str, float]) -> list[dict]:
        """Same rule from zone counts that came from elsewhere (ground truth, boxes)."""
        dt = 0.0 if self.t_prev is None else max(0.0, t - self.t_prev)
        self.t_prev = t
        a = 1.0 if dt == 0 else 1.0 - np.exp(-dt / max(self.scene.smooth_s, 1e-6))
        events = []
        for z in self.scene.zones:
            s = self.st[z.name]
            s.raw = float(counts[z.name])
            s.count = s.raw if not s.history else s.count + a * (s.raw - s.count)
            s.history.append((t, s.count))
            while s.history and s.history[0][0] < t - z.window_s:
                s.history.popleft()
            s.rise = s.count - min(c for _, c in s.history)

            over = s.count >= z.limit
            s.since = (s.since if s.since is not None else t) if over else None
            high = over and t - s.since >= z.hold_s
            surge = z.rise is not None and s.rise >= z.rise

            if s.alert is None and (high or surge):
                s.alert, s.alert_t = ("high" if high else "surge"), t
                events.append(self._event(t, z, s, "start"))
            elif s.alert is not None:
                calm = s.count < z.limit * z.clear_ratio and not surge
                if calm:
                    events.append(self._event(t, z, s, "end"))
                    s.alert, s.alert_t = None, None
                elif s.alert == "surge" and high:
                    s.alert = "high"  # escalate: one alert, so no surge_end, but say it
                    events.append(self._event(t, z, s, "start"))
            s.state = s.alert or ("rising" if over or (z.rise and s.rise >= z.rise / 2) else "ok")
        return events

    def _event(self, t: float, z: Zone, s: ZoneState, kind: str) -> dict:
        e = {"t": round(t, 2), "zone": z.name, "event": f"{s.alert}_{kind}",
             "count": round(s.count, 1), "limit": z.limit, "rise": round(s.rise, 1)}
        if z.area_m2:
            e["per_m2"] = round(s.count / z.area_m2, 2)
        return e

    def snapshot(self) -> dict:
        return {n: {"count": round(s.count, 1), "state": s.state, "rise": round(s.rise, 1)}
                for n, s in self.st.items()}
