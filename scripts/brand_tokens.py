"""The author's brand tokens (v4, petrol and copper, since 2026-12-14) for the app's own overlay
(scripts/render.py), which runs on the board without the author's studio folder. The same
values as the studio's brand/tokens.py and fine.py; the media renderers import those live
through scripts/brand_mark.py.

    import brand_tokens as T
    cv2.rectangle(img, p1, p2, T.bgr(T.AZURE), 2)

Brand surface (cards, charts, the panel beside footage) and footage have separate colors:
copper marks what an image is about and is never drawn on footage; footage gets the CV set
and the three states (amber: a rule is counting toward an alert, red: the app raised an
alert, green: resolved).
"""
import os

# ---- the brand surface ----
INK = (13, 23, 21)            # #0D1715  label plates on footage; the darkest ground
PETROL = (23, 40, 37)         # #172825
PETROL_LIT = (29, 51, 46)     # #1D332E
TEAL = (34, 74, 68)           # #224A44
LINE = (49, 74, 69)           # #314A45  hairlines, chart grid
HAZE = (111, 144, 138)        # #6F908A  connectors, a reference line
TEXT = (242, 244, 238)        # #F2F4EE  bone
TEXT_2 = (172, 190, 185)      # #ACBEB9  secondary text
ACCENT = (236, 138, 70)       # #EC8A46  copper: the key number, the first series; never on footage
LAGOON = (103, 192, 213)      # #67C0D5  the third chart series
SAGE = (165, 211, 155)        # #A5D39B
BG = INK

# ---- footage (the CV set) ----
AZURE = (30, 158, 255)        # #1E9EFF  counted: a detector's boxes
AQUA = (84, 220, 232)         # #54DCE8  zones
ZONE_DEEP = (0, 150, 172)     # #0096AC  the low end of the density heat
LIME = (198, 242, 78)         # #C6F24E  the high end of the density heat

# ---- states, shared by both ----
OK = (78, 214, 140)           # #4ED68C  resolved
WARN = (250, 202, 52)         # #FACA34  the rule is counting toward an alert
ALERT = (240, 52, 58)         # #F0343A  an alert's line and the chip's frame
ALERT_FILL = (178, 24, 32)    # #B21820  the alert chip, behind bone text

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb
