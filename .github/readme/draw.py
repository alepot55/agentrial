#!/usr/bin/env python3
"""Draw the two figures of the README from the recorded run in examples/benchmark,
and the one of examples/noise_floor from its passes.csv.

    pip install agentrial fonttools brotli
    python .github/readme/draw.py Archivo-Variable.woff2

The intervals come from agentrial's own Wilson function. A README cannot load a font, so the
text is set as outlines of Archivo (SIL Open Font License, https://github.com/Omnibus-Type/Archivo).
Each figure comes in light and dark, for a wide and for a narrow column.
"""
import csv
import json
import pathlib
import sys

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from agentrial.metrics.statistical import wilson_confidence_interval

HERE = pathlib.Path(__file__).resolve().parent
RUN = json.loads((HERE.parents[1] / "examples/benchmark/results_haiku.json").read_text())
CASES = {r["test_case"]["name"]: [t["passed"] for t in r["trials"]] for r in RUN["results"]}
NAMES = {
    "simple-math": "247 x 18",
    "capital-lookup": "Capital lookup",
    "multi-step-calculation": "Price with tax",
    "unit-conversion": "Unit conversion",
    "compound-reasoning": "Recipe for seven",
    "ambiguous-query": "Ambiguous query",
    "unnecessary-tool-call": "No tool needed",
}
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", field="#ececec", out="#00854a"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", field="#21262d", out="#2ea56a"),
}


class Face:
    def __init__(self, weight):
        self.font = instantiateVariableFont(TTFont(sys.argv[1]), dict(wght=weight, wdth=88))
        self.cmap, self.glyphs = self.font.getBestCmap(), self.font.getGlyphSet()
        self.upm = self.font["head"].unitsPerEm

    def set(self, s, x, y, size, fill, align=0.0):
        """one line of text; align 0 starts at x, 0.5 is centred on it, 1 ends at it"""
        k = size / self.upm
        x -= align * k * sum(self.glyphs[self.cmap[ord(c)]].width for c in s)
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for c in s:
            glyph = self.glyphs[self.cmap[ord(c)]]
            glyph.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += glyph.width * k
        return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def box(x, y, w, h, fill):
    return f'<path fill="{fill}" d="M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z"/>'


def known(trials, n):
    """passes among the first n trials, and the 95 percent interval agentrial gives for them"""
    k = sum(trials[:n])
    ci = wilson_confidence_interval(k, n)
    return k, float(ci.lower), float(ci.upper)


def cases(c, narrow):
    """what is known of each test after 3 trials, and after 20"""
    size = 18 if narrow else 16
    w, bar, step = (400, 24, 57) if narrow else (846, 30, 40)
    left = [(0, 188), (212, 188)] if narrow else [(130, 296), (504, 296)]
    top = 38 if narrow else 32
    out = ""
    for (x, width), n in zip(left, (3, 20)):
        out += BOLD.set(f"After {n} trials", x, size, size, c["ink"])
        for i, (name, trials) in enumerate(CASES.items()):
            y = top + i * step + (24 if narrow else 0)
            k, lo, hi = known(trials, n)
            out += box(x, y, width, bar, c["field"])
            out += box(x + lo * width, y, (hi - lo) * width, bar, c["out"])
            out += box(x + k / n * width - 3, y, 3, bar, c["ink"])
            base = y - 6 if narrow else y + bar / 2 + size * 0.35
            if narrow:
                out += SANS.set(f"{k}/{n}", x + width, base, size, c["ink"], 1)
            else:
                out += SANS.set(f"{k}/{n}", x + width + 8, base, size, c["ink"])
            if n == 3:
                out += SANS.set(NAMES[name], 0, base, size, c["ink"])
        y = top + len(CASES) * step + (13 if narrow else 6)
        small = size - 1
        for v, align in ((0, 0), (50, 0.5), (100, 1)):
            label = f"{v} percent" if v == 0 else str(v)
            out += SANS.set(label, x + v / 100 * width, y + small * 0.5, small, c["mute"], align)
    return w, y + size * 0.8, out


def trials(c, narrow):
    """247 x 18, one column for each trial: the interval after it, the rate, and if it failed"""
    size = 18 if narrow else 16
    w, h, gutter = (400, 210, 34) if narrow else (846, 230, 40)
    run = CASES["simple-math"]
    step = (w - gutter) / len(run)
    wide = step - (3 if narrow else 5)
    out, top = "", 8
    for v in (0, 50, 100):
        out += SANS.set(str(v), 0, top + h - v / 100 * h + size * 0.35, size - 1, c["mute"])
    for i, passed in enumerate(run):
        x = gutter + i * step
        k, lo, hi = known(run, i + 1)
        out += box(x, top, wide, h, c["field"])
        out += box(x, top + (1 - hi) * h, wide, (hi - lo) * h, c["out"])
        out += box(x, top + (1 - k / (i + 1)) * h, wide, 3, c["ink"])
        out += box(x, top + h + 10, wide, wide if narrow else 16, c["field"] if passed else c["ink"])
        if i + 1 in (1, 5, 10, 15, 20):
            y = top + h + 10 + (wide if narrow else 16) + size + 4
            out += SANS.set(str(i + 1), x + wide / 2, y, size - 1, c["mute"], 0.5)
    return w, y + 6, out


def shift():
    """chance of each change in tasks passed, from one run to the next with one trial per task

    Exact, averaged over the systems. Of 5 trials with k passes two are drawn, one for each run:
    a task is lost with chance k (5 - k) / 20, and won with the same.
    """
    rows = list(csv.reader((HERE.parents[1] / "examples/noise_floor/passes.csv").open()))[1:]
    passes = np.array([[int(n) for n in row[1:]] for row in rows]).T
    total = np.zeros(2 * len(rows) + 1)
    for system in passes:
        chance = np.ones(1)
        for k in system:
            p = k * (5 - k) / 20
            chance = np.convolve(chance, [p, 1 - 2 * p, p])
        total += chance / len(passes)
    return len(rows), total


def noise(c, narrow):
    """how the score of a system moves between two runs with no change"""
    size = 18 if narrow else 16
    w, h, reach = (400, 200, 12) if narrow else (846, 230, 14)
    tasks, chance = shift()
    step = w / (2 * reach + 1)
    top = size * 2.6
    lower = sum(chance[tasks + d] for d in range(-tasks, 0) if -d / tasks >= 0.02)
    out = BOLD.set(f"{lower:.0%} of second runs", 0, size, size, c["out"])
    out += BOLD.set("are 2 points lower or more", 0, size * 2.3, size, c["out"])
    peak = chance.max()
    for d in range(-reach, reach + 1):
        tall = chance[tasks + d] / peak * h
        x = (d + reach) * step
        fill = c["out"] if -d / tasks >= 0.02 else c["field"]
        out += box(x, top + h - tall, step - (2 if narrow else 4), tall, fill)
    y = top + h + size * 1.3
    for points in (-10, -5, 0, 5, 10):
        x = (points / 100 * tasks + reach + 0.5) * step - 1
        label = "same score" if points == 0 else f"{points:+d}".replace("-", "\u2212")
        out += SANS.set(label, x, y, size - 1, c["mute"], 0.5)
    return w, y + size * 0.5, out


if __name__ == "__main__":
    SANS, BOLD = Face(500), Face(600)
    for draw in (cases, trials, noise):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                w, h, body = draw(colours, size == "narrow")
                (HERE / f"{draw.__name__}-{size}-{theme}.svg").write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" '
                    f'width="{w}" height="{h:.0f}">{body}</svg>\n'
                )
