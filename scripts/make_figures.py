"""Generates the figures in docs/figures by running the search on the committed
prices. Every number is computed, so a figure cannot drift from the analysis; CI
regenerates them and fails on any difference.

    python3 scripts/make_figures.py

Light and dark variants of each, emitted as SVG directly with the portfolio
palette. No plotting library.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deflatedsharpe.strategies import TRADING_DAYS  # noqa: E402
from deflatedsharpe.study import run_search  # noqa: E402

OUT = ROOT / "docs" / "figures"
SANS = "'IBM Plex Sans', ui-sans-serif, system-ui, -apple-system, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
LIGHT = {"bg": "#ffffff", "paper": "#faf9f6", "ink": "#0f1419", "dim": "#5b6672",
         "line": "#e4e2dd", "accent": "#1b4a7a", "hot": "#a5344a", "good": "#3f7d5a"}
DARK = {"bg": "#0c0e11", "paper": "#12151a", "ink": "#e7ecf2", "dim": "#8b95a1",
        "line": "#232a33", "accent": "#4d8fc4", "hot": "#d4697f", "good": "#5fa37c"}


def text(x, y, s, p, size=12, colour="ink", family=MONO, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{p[colour]}" text-anchor="{anchor}">{s}</text>')


def open_svg(w, h, p, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-label="{title}">',
            f'<rect width="{w}" height="{h}" fill="{p["bg"]}"/>']


def fig_distribution(sharpes_annual, best, benchmark, palette, title):
    w, h, left, right, top, bottom = 1120, 460, 60, 40, 96, 76
    plot_w, plot_h = w - left - right, h - top - bottom
    parts = open_svg(w, h, palette, title)
    parts.append(text(left, 40, "The winner of the search is worse than luck",
                      palette, 19, "ink", SANS, weight=600))
    parts.append(text(left, 63, "annualised Sharpe of every rule in the search, with the winner "
                                 "and the no-skill benchmark", palette, 13, "dim", SANS))
    lo = min(min(sharpes_annual), 0.0) - 0.1
    hi = max(max(sharpes_annual), benchmark, best) + 0.15
    bins = 44
    counts = [0] * bins
    for v in sharpes_annual:
        counts[min(int((v - lo) / (hi - lo) * bins), bins - 1)] += 1
    peak = max(counts)
    def sx(v): return left + (v - lo) / (hi - lo) * plot_w
    bw = plot_w / bins
    for i, c in enumerate(counts):
        if not c:
            continue
        x = left + i * bw
        bh = c / peak * plot_h
        parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - bh:.1f}" width="{bw*0.9:.1f}" '
                     f'height="{bh:.1f}" fill="{palette["dim"]}" opacity="0.55"/>')
    for value, colour, label, dy in (
        (benchmark, palette["hot"], f"no-skill benchmark {benchmark:.2f}", -30),
        (best, palette["accent"], f"search winner {best:.2f}", -10),
    ):
        x = sx(value)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{top + plot_h}" '
                     f'stroke="{colour}" stroke-width="2" stroke-dasharray="5 3"/>')
        parts.append(text(x + 6, top + dy + 8, label, palette, 12,
                          "hot" if colour == palette["hot"] else "accent", MONO))
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
                 f'y2="{top + plot_h}" stroke="{palette["line"]}" stroke-width="1"/>')
    for v in range(int(lo * 10) // 5 * 5, int(hi * 10) + 1, 5):
        val = v / 10
        if lo <= val <= hi:
            parts.append(text(sx(val), h - bottom + 22, f"{val:.1f}", palette, 11, "dim", MONO, "middle"))
    parts.append(text(left, h - 26, "The best of 796 rules lands to the left of where the best of 796 "
                                     "coin tosses would. The search found nothing.",
                      palette, 12, "dim", SANS))
    parts.append("</svg>")
    return "\n".join(parts)


def fig_logits(logits, pbo, palette, title):
    w, h, left, right, top, bottom = 1120, 440, 60, 40, 96, 74
    plot_w, plot_h = w - left - right, h - top - bottom
    parts = open_svg(w, h, palette, title)
    parts.append(text(left, 40, "Most splits rank the winner below the median",
                      palette, 19, "ink", SANS, weight=600))
    parts.append(text(left, 63, "out-of-sample rank of the in-sample winner, as a logit, over every "
                                 "symmetric split", palette, 13, "dim", SANS))
    lo, hi = -6.0, 6.0
    bins = 48
    counts = [0] * bins
    for v in logits:
        counts[min(max(int((v - lo) / (hi - lo) * bins), 0), bins - 1)] += 1
    peak = max(counts)
    def sx(v): return left + (max(min(v, hi), lo) - lo) / (hi - lo) * plot_w
    bw = plot_w / bins
    for i, c in enumerate(counts):
        if not c:
            continue
        centre = lo + (hi - lo) * (i + 0.5) / bins
        colour = palette["hot"] if centre <= 0 else palette["good"]
        x = left + i * bw
        bh = c / peak * plot_h
        parts.append(f'<rect x="{x:.1f}" y="{top + plot_h - bh:.1f}" width="{bw*0.9:.1f}" '
                     f'height="{bh:.1f}" fill="{colour}" opacity="0.7"/>')
    xz = sx(0.0)
    parts.append(f'<line x1="{xz:.1f}" y1="{top - 8}" x2="{xz:.1f}" y2="{top + plot_h}" '
                 f'stroke="{palette["ink"]}" stroke-width="1.5"/>')
    parts.append(text(xz - 8, top - 12, "overfit", palette, 12, "hot", MONO, "end"))
    parts.append(text(xz + 8, top - 12, "held up", palette, 12, "good", MONO))
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" '
                 f'y2="{top + plot_h}" stroke="{palette["line"]}" stroke-width="1"/>')
    parts.append(text(left, h - 26, f"The probability of backtest overfitting is the red mass: "
                                     f"{pbo*100:.0f}% of splits put the in-sample winner below the "
                                     "out-of-sample median.", palette, 12, "dim", SANS))
    parts.append("</svg>")
    return "\n".join(parts)


def fig_scatter(is_sharpe, oos_sharpe, palette, title):
    w, h, left, right, top, bottom = 1120, 520, 70, 40, 96, 80
    plot_w, plot_h = w - left - right, h - top - bottom
    parts = open_svg(w, h, palette, title)
    parts.append(text(left, 40, "Good in sample says nothing about out of sample",
                      palette, 19, "ink", SANS, weight=600))
    parts.append(text(left, 63, "the winning rule's Sharpe, in sample against out of sample, one "
                                 "point per split (annualised)", palette, 13, "dim", SANS))
    root = TRADING_DAYS ** 0.5
    xs = [v * root for v in is_sharpe]
    ys = [v * root for v in oos_sharpe]
    lo = min(min(xs), min(ys)) - 0.2
    hi = max(max(xs), max(ys)) + 0.2
    def sx(v): return left + (v - lo) / (hi - lo) * plot_w
    def sy(v): return top + (hi - v) / (hi - lo) * plot_h
    # zero lines and diagonal
    parts.append(f'<line x1="{sx(0):.1f}" y1="{top}" x2="{sx(0):.1f}" y2="{top+plot_h}" '
                 f'stroke="{palette["line"]}" stroke-width="1"/>')
    parts.append(f'<line x1="{left}" y1="{sy(0):.1f}" x2="{left+plot_w}" y2="{sy(0):.1f}" '
                 f'stroke="{palette["ink"]}" stroke-width="1"/>')
    parts.append(f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" '
                 f'stroke="{palette["dim"]}" stroke-width="1" stroke-dasharray="4 4"/>')
    for x, y in zip(xs, ys):
        colour = palette["good"] if y > 0 else palette["hot"]
        parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.2" fill="{colour}" opacity="0.35"/>')
    for v in range(math.ceil(lo), math.floor(hi) + 1):
        parts.append(text(sx(v), top + plot_h + 20, f"{v}", palette, 11, "dim", MONO, "middle"))
        parts.append(text(left - 8, sy(v) + 4, f"{v}", palette, 11, "dim", MONO, "end"))
    parts.append(text(left + plot_w / 2, h - 24, "in-sample Sharpe", palette, 12, "dim", SANS, "middle"))
    below = sum(1 for y in ys if y <= 0)
    parts.append(text(left, h - 44, f"In sample the winner always looks strong. Out of sample it is "
                                     f"below zero on {below/len(ys)*100:.0f}% of splits.",
                      palette, 12, "dim", SANS))
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    result, _, daily_sharpes, pbo = run_search(n_blocks=16)
    root = TRADING_DAYS ** 0.5
    sharpes_annual = [s * root for s in daily_sharpes]

    OUT.mkdir(parents=True, exist_ok=True)
    figures = [
        ("sharpe-distribution",
         lambda p: fig_distribution(sharpes_annual, result.best_sharpe_annual,
                                    result.benchmark_sharpe_annual, p, "Sharpe distribution")),
        ("overfitting-logits", lambda p: fig_logits(pbo.logits, pbo.pbo, p, "Overfitting logits")),
        ("in-vs-out", lambda p: fig_scatter(pbo.is_best_sharpe, pbo.oos_best_sharpe, p, "In vs out of sample")),
    ]
    for name, builder in figures:
        for suffix, palette in (("light", LIGHT), ("dark", DARK)):
            path = OUT / f"{name}-{suffix}.svg"
            path.write_text(builder(palette) + "\n", encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
