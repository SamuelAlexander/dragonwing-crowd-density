"""Draw a density map, the zones and their state over a video frame (BGR, in place).

Look (the author's brand: the scene first, fine lines, ink plates with bone text, a state
color only where something needs attention):
  - heat map: the density map upsampled to the frame, deep aqua where people are, through
    aqua and lime to bone where they are packed, more opaque as it rises. Empty floor stays
    in natural color. Never a state color: a heat map is not an alarm.
  - zones: a solid 6 px band just inside the boundary over a light tint of the same color:
    aqua while calm, amber while the count is at the limit or climbing (the rule is counting
    toward an alert), red once the app has raised an alert; an ink tag with the zone's count
    and limit inside the zone's bottom-left corner, a solid red chip while its alert is on.
  - top left: scene title and people in view; top right: camera and clock, on ink plates.
The same OpenCV and Pillow calls per frame as before the restyle, so the app's speed with
video on is unchanged.

    r = Renderer(1920, 1080, heat_max=0.25)
    r.draw(frame, dmap, scene, rule.snapshot(), clock="00:41")
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import brand_tokens as T

STATE_RGB = {"ok": T.AQUA, "rising": T.WARN, "high": T.ALERT, "surge": T.ALERT}
STATE_WORD = {"high": "OVER LIMIT", "surge": "FILLING FAST"}

# Heat ramp (the brand's fine.heat): deep aqua -> aqua -> lime -> bone, by density.
_RAMP_X = np.array([0.0, 0.4, 0.8, 1.0])
_RAMP = np.array([T.ZONE_DEEP, T.AQUA, T.LIME, T.TEXT], np.float32)[:, ::-1]
HEAT_TOP = 0.62   # the heat's opacity where it is densest: the footage still shows through


def heat_rgb(v: np.ndarray) -> np.ndarray:
    """v in [0, 1] -> BGR float colors along the ramp."""
    out = np.empty(v.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, _RAMP_X, _RAMP[:, c])
    return out


ZONE_FILL = 0.14  # a light tint in the zone's color under its solid band
ZONE_BAND = 6.0   # the band's width, px per 1600 px of frame width


def zone_fill(frame: np.ndarray, pts: np.ndarray, bgr, alpha: float = ZONE_FILL) -> None:
    """Tint the inside of a zone polygon; drawn before the heat so the dots stay on top."""
    layer = frame.copy()
    cv2.fillPoly(layer, [pts], bgr, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)


def heat_alpha(v: np.ndarray, opacity: float = HEAT_TOP) -> np.ndarray:
    """The heat's opacity for v in [0, 1]: nothing on empty floor, rising with the density."""
    return np.clip((v - 0.04) / 0.6, 0, 1) ** 0.8 * opacity


def heat_overlay(frame: np.ndarray, dmap: np.ndarray, heat_max: float,
                 opacity: float = HEAT_TOP) -> None:
    """Blend the density map over the frame. heat_max: people per map cell at full color."""
    h, w = frame.shape[:2]
    d = cv2.GaussianBlur(dmap.astype(np.float32), (0, 0), 1.0)
    v = np.clip(cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC) / heat_max, 0, 1)
    a = heat_alpha(v, opacity)[..., None]
    frame[:] = (frame * (1 - a) + heat_rgb(v) * a).astype(np.uint8)


class Renderer:
    def __init__(self, width: int, height: int, heat_max: float = 0.25):
        self.w, self.h, self.heat_max = width, height, heat_max
        self.u = height / 1080
        self.font = {k: ImageFont.truetype(T.FONT[k], self.px(s)) for k, s in
                     (("Bold", 30), ("SemiBold", 24))}
        self.big = ImageFont.truetype(T.FONT["ExtraBold"], self.px(44))

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    def _pts(self, poly) -> np.ndarray:
        return np.array([(x * self.w, y * self.h) for x, y in poly], np.int32)

    def draw(self, frame, dmap, scene, snap: dict, clock: str = "", heat: bool = True,
             total: float | None = None) -> None:
        for z in scene.zones:
            zone_fill(frame, self._pts(z.polygon), T.bgr(STATE_RGB[snap[z.name]["state"]]))
        if heat:
            heat_overlay(frame, dmap, self.heat_max)
        for z in scene.zones:
            rgb = STATE_RGB[snap[z.name]["state"]]
            pts = self._pts(z.polygon)
            band = max(2, round(ZONE_BAND * self.w / 1600))
            cv2.polylines(frame, [pts], True, T.bgr(T.INK), band + 2, cv2.LINE_AA)
            cv2.polylines(frame, [pts], True, T.bgr(rgb), band, cv2.LINE_AA)
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(img)
        for z in scene.zones:
            s = snap[z.name]
            pts = self._pts(z.polygon)
            # Tag inside the zone's bottom-left corner: zones often run off the top of the
            # frame (heads can't be up there), where a tag would hide under the title box.
            yb = int(pts[:, 1].max())
            x = int(pts[pts[:, 1] >= yb - self.px(4), 0].min()) + self.px(12)
            y = min(yb, self.h) - self.px(16)
            alert = s["state"] in STATE_WORD
            text = f"{z.label}  {s['count']:.0f} / {z.limit:.0f}"
            if alert:       # the alert: a solid chip, bone on red in a red frame
                self._tag(dr, x, y, f"{STATE_WORD[s['state']]}  {text}", T.ALERT_FILL, T.TEXT, frame=T.ALERT)
            else:           # calm or counting: an ink plate, the figures amber while counting
                self._tag(dr, x, y, text, T.INK, T.WARN if s["state"] == "rising" else T.TEXT)
        n = total if total is not None else float(dmap.sum())
        self._osd(dr, scene.title, f"People in view  {n:.0f}", scene.camera, clock)
        frame[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

    def _tag(self, dr, x, y_bottom, text, bg, fg, frame=None):
        f = self.font["Bold" if frame else "SemiBold"]
        pad = self.px(10)
        l, t, r, b = dr.textbbox((0, 0), text, font=f)
        w, h = r - l + 2 * pad, b - t + 2 * pad
        x = min(max(0, x), self.w - w)
        y1 = max(0, y_bottom - h - self.px(4))
        dr.rectangle([x, y1, x + w, y1 + h], fill=bg, outline=frame, width=self.px(2) if frame else 0)
        dr.text((x + pad - l, y1 + pad - t), text, font=f, fill=fg)

    def _osd(self, dr, title, line2, camera, clock):
        pad, m = self.px(18), self.px(24)
        ft, fs = self.font["Bold"], self.font["SemiBold"]
        w = max(dr.textlength(title, ft), dr.textlength(line2, fs)) + 2 * pad + self.px(6)
        h = self.px(30) + self.px(24) + 3 * pad
        dr.rectangle([m, m, m + w, m + h], fill=T.INK)
        dr.text((m + pad + self.px(3), m + pad), title, font=ft, fill=T.TEXT, anchor="lt")
        dr.text((m + pad + self.px(3), m + 2 * pad + self.px(30)), line2, font=fs,
                fill=T.TEXT_2, anchor="lt")
        right = f"{camera}   {clock}".strip()
        rw = dr.textlength(right, fs) + 2 * pad
        dr.rectangle([self.w - m - rw, m, self.w - m, m + self.px(24) + 2 * pad], fill=T.INK)
        dr.text((self.w - m - rw + pad, m + pad), right, font=fs, fill=T.TEXT_2, anchor="lt")
