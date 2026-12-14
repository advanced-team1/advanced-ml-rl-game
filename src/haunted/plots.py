"""Dependency-free SVG charts for the Phase 3 comparison (Member 5).

The headless project uses only the standard library, so the charts are written
as plain SVG. Browsers, Word, PowerPoint and most report tools open SVG files.
"""

from math import floor, log10
from xml.sax.saxutils import escape

WIDTH, HEIGHT = 720, 430
LEFT, RIGHT, TOP, BOTTOM = 78, 24, 56, 92
INK, GRID, MUTED = "#1f2933", "#d9dee3", "#5f6c7b"
DASHES = ("", "7 4", "2 3")


def nice_ticks(low: float, high: float, count: int = 6) -> list[float]:
    """Round tick values that cover [low, high]."""
    if high <= low:
        high = low + 1.0
    raw = (high - low) / count
    magnitude = 10 ** floor(log10(raw))
    step = min(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    tick = floor(low / step) * step
    ticks = []
    while tick < high + step * 1e-9:
        ticks.append(round(tick, 10))
        tick += step
    if ticks[-1] < high - step * 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def log_ticks(low: float, high: float) -> list[float]:
    first, last = floor(log10(low)), floor(log10(high))
    if 10**last < high:
        last += 1
    return [10.0**power for power in range(first, last + 1)]


def _text(x, y, content, *, size=12, anchor="middle", weight="normal", fill=INK, rotate=None):
    transform = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" fill="{fill}"{transform}>{escape(str(content))}</text>'
    )


def _label(value: float) -> str:
    return f"{value:g}"


class _Frame:
    """Shared axes, title and wrapper for every chart."""

    def __init__(self, title, description, y_label, y_ticks, y_log, note):
        self.title, self.description, self.note = title, description, note
        self.y_label, self.y_ticks, self.y_log = y_label, y_ticks, y_log
        self.low, self.high = y_ticks[0], y_ticks[-1]
        self.plot_w = WIDTH - LEFT - RIGHT
        self.plot_h = HEIGHT - TOP - BOTTOM
        self.parts: list[str] = []

    def y(self, value: float) -> float:
        if self.y_log:
            value = max(value, self.low)
            fraction = (log10(value) - log10(self.low)) / (log10(self.high) - log10(self.low))
        else:
            fraction = (value - self.low) / (self.high - self.low)
        return TOP + self.plot_h * (1 - fraction)

    def axes(self) -> None:
        for tick in self.y_ticks:
            y = self.y(tick)
            self.parts.append(
                f'<line x1="{LEFT}" y1="{y:.1f}" x2="{WIDTH - RIGHT}" y2="{y:.1f}" '
                f'stroke="{GRID}" stroke-width="1"/>'
            )
            self.parts.append(_text(LEFT - 8, y + 4, _label(tick), size=11, anchor="end", fill=MUTED))
        self.parts.append(_text(18, TOP + self.plot_h / 2, self.y_label, size=12, rotate=-90))

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="t d" '
            f'font-family="Helvetica, Arial, sans-serif">'
            f'<title id="t">{escape(self.title)}</title><desc id="d">{escape(self.description)}</desc>'
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>'
            + _text(WIDTH / 2, 28, self.title, size=15, weight="bold")
        )
        foot = _text(WIDTH / 2, HEIGHT - 12, self.note, size=11, fill=MUTED) if self.note else ""
        return head + "".join(self.parts) + foot + "</svg>\n"


def bar_chart(
    title: str,
    y_label: str,
    bars: list[dict],
    *,
    y_log: bool = False,
    y_range: tuple[float, float] | None = None,
    note: str = "",
    value_format: str = "{:.2f}",
) -> str:
    """Bars with optional error whiskers and individual run dots.

    Each bar is {"label": str | list[str], "value": float, "color": str,
    "error": float | None, "points": list[float]}.
    """
    values = [v for b in bars for v in [b["value"], *b.get("points", [])]]
    errors = [b.get("error") or 0.0 for b in bars]
    top = max(b["value"] + e for b, e in zip(bars, errors))
    top = max(top, *values)
    if y_log:
        positive = [v for v in values if v > 0]
        ticks = log_ticks(min(positive) * 0.5, top * 1.1)
    elif y_range:
        ticks = nice_ticks(*y_range)
    else:
        bottom = min(0.0, *(b["value"] - e for b, e in zip(bars, errors)), *values)
        ticks = nice_ticks(bottom, top + 0.08 * (top - bottom or 1))
    frame = _Frame(
        title,
        f"Bar chart: {title}. " + "; ".join(
            f"{' '.join(b['label']) if isinstance(b['label'], list) else b['label']}: "
            + value_format.format(b["value"]) for b in bars
        ),
        y_label, ticks, y_log, note,
    )
    frame.axes()
    slot = frame.plot_w / len(bars)
    base = frame.y(max(frame.low, 1e-12) if y_log else max(0.0, frame.low))
    for i, bar in enumerate(bars):
        center = LEFT + slot * (i + 0.5)
        width = min(110.0, slot * 0.55)
        y = frame.y(bar["value"])
        frame.parts.append(
            f'<rect x="{center - width / 2:.1f}" y="{min(y, base):.1f}" width="{width:.1f}" '
            f'height="{abs(base - y):.1f}" fill="{bar["color"]}" fill-opacity="0.85"/>'
        )
        error = bar.get("error")
        if error:
            lo_y, hi_y = frame.y(bar["value"] - error), frame.y(bar["value"] + error)
            frame.parts.append(
                f'<path d="M{center:.1f} {lo_y:.1f}V{hi_y:.1f}M{center - 8:.1f} {lo_y:.1f}h16'
                f'M{center - 8:.1f} {hi_y:.1f}h16" stroke="{INK}" stroke-width="1.6" fill="none"/>'
            )
        points = bar.get("points", [])
        for j, point in enumerate(points):
            dx = (j - (len(points) - 1) / 2) * 12
            frame.parts.append(
                f'<circle cx="{center + dx:.1f}" cy="{frame.y(point):.1f}" r="3.6" '
                f'fill="#ffffff" stroke="{INK}" stroke-width="1.4"/>'
            )
        if bar["value"] < 0:
            label_y = base - 8
        else:
            label_y = min(frame.y(bar["value"] + (error or 0.0)), y) - 8
        frame.parts.append(_text(center, label_y, value_format.format(bar["value"]), size=12, weight="bold"))
        lines = bar["label"] if isinstance(bar["label"], list) else [bar["label"]]
        for k, line in enumerate(lines):
            frame.parts.append(_text(center, HEIGHT - BOTTOM + 22 + 15 * k, line, size=12))
    frame.parts.append(
        f'<line x1="{LEFT}" y1="{TOP + frame.plot_h}" x2="{WIDTH - RIGHT}" y2="{TOP + frame.plot_h}" '
        f'stroke="{INK}"/>'
    )
    if not y_log and frame.low < 0 < frame.high:
        zero = frame.y(0.0)
        frame.parts.append(
            f'<line x1="{LEFT}" y1="{zero:.1f}" x2="{WIDTH - RIGHT}" y2="{zero:.1f}" stroke="{INK}"/>'
        )
    return frame.render()


def line_chart(
    title: str,
    x_label: str,
    y_label: str,
    series: list[dict],
    *,
    note: str = "",
    max_points: int = 500,
    legend: str = "top",
) -> str:
    """Lines over a numeric x axis. Each series is {"label", "xs", "ys", "color", "dash"}."""
    all_y = [y for s in series for y in s["ys"]]
    all_x = [x for s in series for x in s["xs"]]
    ticks = nice_ticks(min(all_y), max(all_y))
    x_ticks = nice_ticks(min(all_x), max(all_x), count=6)
    x_low, x_high = x_ticks[0], x_ticks[-1]
    frame = _Frame(
        title,
        f"Line chart: {title}. Series: " + ", ".join(s["label"] for s in series),
        y_label, ticks, False, note,
    )
    frame.axes()

    def px(x: float) -> float:
        return LEFT + frame.plot_w * (x - x_low) / (x_high - x_low)

    for tick in x_ticks:
        frame.parts.append(_text(px(tick), TOP + frame.plot_h + 18, _label(tick), size=11, fill=MUTED))
    frame.parts.append(_text(LEFT + frame.plot_w / 2, TOP + frame.plot_h + 40, x_label, size=12))
    frame.parts.append(
        f'<line x1="{LEFT}" y1="{TOP + frame.plot_h}" x2="{WIDTH - RIGHT}" y2="{TOP + frame.plot_h}" '
        f'stroke="{INK}"/>'
    )
    for s in series:
        stride = max(1, len(s["xs"]) // max_points)
        pairs = list(zip(s["xs"], s["ys"]))[::stride]
        if pairs[-1] != (s["xs"][-1], s["ys"][-1]):
            pairs.append((s["xs"][-1], s["ys"][-1]))
        path = " ".join(f"{px(x):.1f},{frame.y(y):.1f}" for x, y in pairs)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        frame.parts.append(
            f'<polyline points="{path}" fill="none" stroke="{s["color"]}" stroke-width="1.8"{dash}/>'
        )
    for i, s in enumerate(series):
        if legend == "bottom":
            y = TOP + frame.plot_h - 12 - 16 * (len(series) - 1 - i)
        else:
            y = TOP + 14 + 16 * i
        x = WIDTH - RIGHT - 190
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        frame.parts.append(
            f'<line x1="{x}" y1="{y - 4}" x2="{x + 26}" y2="{y - 4}" stroke="{s["color"]}" '
            f'stroke-width="2"{dash}/>'
        )
        frame.parts.append(_text(x + 34, y, s["label"], size=11, anchor="start"))
    return frame.render()
