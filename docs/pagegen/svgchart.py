"""Small SVG chart helpers for the project page (no JS, no external assets).

Charts: multi-panel line charts and horizontal bar charts. Text labels can be bilingual: pass a tuple
(en, zh) and the page CSS shows one of them.
"""
from __future__ import annotations

import html
import math

FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK = "#1f2430"
MUTED = "#6b7280"
GRID = "#e5e7eb"
AXIS = "#9ca3af"


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=12, anchor="start", color=INK, weight="normal", extra=""):
    """SVG text; s may be a str or an (en, zh) tuple."""
    if isinstance(s, (tuple, list)):
        en, zh = s
        return (text(x, y, en, size, anchor, color, weight, extra + ' class="en"')
                + text(x, y, zh, size, anchor, color, weight, extra + ' class="zh"'))
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}" font-family="{FONT}" {extra}>{esc(s)}</text>')


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    start = math.ceil(lo / step - 1e-9) * step
    out, v = [], start
    while v <= hi + 1e-9 * step:
        out.append(round(v, 10))
        v += step
    return out


def log_ticks(lo: float, hi: float) -> list[float]:
    out = []
    for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** e
            if lo * 0.999 <= v <= hi * 1.001:
                out.append(v)
    return out


def fmt_tick(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e9:
        return f"{v/1e9:g}B"
    if a >= 1e6:
        return f"{v/1e6:g}M"
    if a >= 1e3:
        return f"{v/1e3:g}k"
    if a >= 1:
        return f"{v:g}"
    return f"{v:.3g}"


def line_panel(p: dict, x0: float, y0: float, w: float, h: float) -> str:
    """p: {title, xlabel, ylabel, xlog, xrange, yrange, series:[{label,color,x,y,dash,width,opacity}], legend}"""
    ml, mr, mt, mb = 52, 10, 26, 40
    pw, ph = w - ml - mr, h - mt - mb
    xs = [v for s in p["series"] for v in s["x"]]
    ys = [v for s in p["series"] for v in s["y"]]
    xlog = p.get("xlog", False)
    xlo, xhi = p.get("xrange") or (min(xs), max(xs))
    ylo, yhi = p.get("yrange") or (min(ys), max(ys))
    if xlog:
        fx = lambda v: x0 + ml + (math.log10(v) - math.log10(xlo)) / (math.log10(xhi) - math.log10(xlo)) * pw
        xt = p.get("xticks") or log_ticks(xlo, xhi)
    else:
        fx = lambda v: x0 + ml + (v - xlo) / (xhi - xlo) * pw
        xt = p.get("xticks") or nice_ticks(xlo, xhi, 5)
    fy = lambda v: y0 + mt + (1 - (v - ylo) / (yhi - ylo)) * ph
    yt = p.get("yticks") or nice_ticks(ylo, yhi, 5)
    out = [text(x0 + ml, y0 + 16, p.get("title", ""), 13, weight="600")]
    for v in yt:
        if ylo <= v <= yhi:
            yy = fy(v)
            out.append(f'<line x1="{x0+ml}" x2="{x0+ml+pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
            out.append(text(x0 + ml - 6, yy + 4, p.get("yfmt", fmt_tick)(v), 11, "end", MUTED))
    for v in xt:
        if xlo <= v <= xhi:
            xx = fx(v)
            out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{y0+mt+ph}" y2="{y0+mt+ph+4}" stroke="{AXIS}"/>')
            out.append(text(xx, y0 + mt + ph + 16, p.get("xfmt", fmt_tick)(v), 11, "middle", MUTED))
    out.append(f'<line x1="{x0+ml}" x2="{x0+ml+pw}" y1="{y0+mt+ph}" y2="{y0+mt+ph}" stroke="{AXIS}"/>')
    out.append(text(x0 + ml + pw / 2, y0 + h - 6, p.get("xlabel", ""), 11, "middle", MUTED))
    out.append(text(x0 + 12, y0 + mt + ph / 2, p.get("ylabel", ""), 11, "middle", MUTED,
                    extra=f'transform="rotate(-90 {x0+12:.1f} {y0+mt+ph/2:.1f})"'))
    clip = f"clip{abs(hash((x0, y0, p.get('title', '') if isinstance(p.get('title',''), str) else p['title'][0])))}"
    out.append(f'<clipPath id="{clip}"><rect x="{x0+ml}" y="{y0+mt}" width="{pw}" height="{ph}"/></clipPath>')
    for s in p["series"]:
        pts = [(fx(a), fy(b)) for a, b in zip(s["x"], s["y"]) if (not xlog or a > 0)]
        if not pts:
            continue
        d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        out.append(f'<path d="{d}" fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 1.6)}" '
                   f'stroke-opacity="{s.get("opacity", 1)}"{dash} clip-path="url(#{clip})"/>')
    # legend (top-right inside panel)
    leg = [s for s in p["series"] if s.get("label")]
    if leg and p.get("legend", True):
        if p.get("legend_pos") == "bl":
            lx = x0 + ml + 160
            ly = y0 + mt + ph - 8 - 15 * (len(leg) - 1)
        else:
            lx = x0 + ml + pw - 6
            ly = y0 + mt + 12
        for i, s in enumerate(leg):
            yy = ly + i * 15
            dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
            out.append(f'<line x1="{lx-150}" x2="{lx-132}" y1="{yy-4}" y2="{yy-4}" stroke="{s["color"]}" '
                       f'stroke-width="2"{dash}/>')
            out.append(text(lx - 127, yy, s["label"], 11, "start", INK))
    return "\n".join(out)


def line_figure(panels: list[dict], width: int = 880, height: int = 300, cols: int | None = None) -> str:
    cols = cols or len(panels)
    rows = math.ceil(len(panels) / cols)
    pw = width / cols
    body = [line_panel(p, (i % cols) * pw, (i // cols) * height, pw, height) for i, p in enumerate(panels)]
    H = rows * height
    return (f'<svg viewBox="0 0 {width} {H}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">'
            + "\n".join(body) + "</svg>")


def hbar_figure(panels: list[dict], width: int = 880, row_h: int = 24, label_w: int = 230,
                value_fmt=lambda v: f"{v:.4f}", tick_fmt=None) -> str:
    """panels: [{title, rows:[{label, value, color, pattern(bool), note}], xmax, ref:[{value,label,color}]}].
    Panels are laid out side by side; row labels are drawn only on the first panel."""
    n = len(panels)
    nrows = max(len(p["rows"]) for p in panels)
    top, bottom = 34, 34
    H = top + nrows * row_h + bottom
    gap = 24
    avail = width - label_w - gap * (n - 1) - 10
    pw = avail / n
    out = ['<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
           'patternTransform="rotate(45)"><rect width="6" height="6" fill="#e5e7eb"/>'
           '<line x1="0" y1="0" x2="0" y2="6" stroke="#9ca3af" stroke-width="2"/></pattern></defs>']
    for j, p in enumerate(panels):
        x0 = label_w + j * (pw + gap)
        vals = [r["value"] for r in p["rows"] if r.get("value") is not None]
        xmax = p.get("xmax") or (max(vals) * 1.18 if vals else 1)
        fx = lambda v: x0 + v / xmax * (pw - 50)
        out.append(text(x0, 18, p.get("title", ""), 13, weight="600"))
        for t in nice_ticks(0, xmax, 4):
            if t <= xmax:
                xx = fx(t)
                out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{top-6}" y2="{top+nrows*row_h}" stroke="{GRID}"/>')
                out.append(text(xx, top + nrows * row_h + 15, (tick_fmt or value_fmt)(t) if t else "0", 10, "middle", MUTED))
        for i, r in enumerate(p["rows"]):
            y = top + i * row_h
            if j == 0:
                out.append(text(label_w - 10, y + row_h * 0.62, r["label"], 12, "end", INK))
            v = r.get("value")
            if v is None:
                out.append(text(x0 + 4, y + row_h * 0.62, r.get("note", "n/a"), 11, "start", MUTED))
                continue
            fill = "url(#hatch)" if r.get("pattern") else r["color"]
            stroke = f' stroke="{r["color"]}" stroke-width="1"' if r.get("pattern") else ""
            out.append(f'<rect x="{x0:.1f}" y="{y+4:.1f}" width="{max(fx(v)-x0, 1):.1f}" height="{row_h-8}" '
                       f'fill="{fill}"{stroke} rx="2"/>')
            lab = value_fmt(v) + (f"  {r['note']}" if r.get("note") else "")
            out.append(text(fx(v) + 5, y + row_h * 0.62, lab, 11, "start", INK))
        for ref in p.get("ref", []):
            xx = fx(ref["value"])
            out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{top-8}" y2="{top+nrows*row_h}" '
                       f'stroke="{ref.get("color", INK)}" stroke-dasharray="4 3" stroke-width="1.4"/>')
            out.append(text(xx + 3, top - 10, ref["label"], 10, "start", ref.get("color", INK)))
        if p.get("xlabel"):
            out.append(text(x0 + (pw - 50) / 2, H - 4, p["xlabel"], 11, "middle", MUTED))
    return (f'<svg viewBox="0 0 {width} {H}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">'
            + "\n".join(out) + "</svg>")


def vbar_figure(groups: list[str], series: list[dict], width: int = 880, height: int = 280,
                ylabel="", value_fmt=lambda v: f"{v:.0f}", title="") -> str:
    """Grouped vertical bars. groups: category labels; series: [{label, color, values:[...]}]."""
    ml, mr, mt, mb = 56, 10, 40, 46
    pw, ph = width - ml - mr, height - mt - mb
    vals = [v for s in series for v in s["values"] if v is not None]
    ymax = max(vals) * 1.15 if vals else 1
    fy = lambda v: mt + (1 - v / ymax) * ph
    out = [text(ml, 16, title, 13, weight="600")]
    for t in nice_ticks(0, ymax, 4):
        yy = fy(t)
        out.append(f'<line x1="{ml}" x2="{ml+pw}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
        out.append(text(ml - 6, yy + 4, value_fmt(t), 11, "end", MUTED))
    gw = pw / len(groups)
    bw = min(42, gw * 0.8 / len(series))
    for g, lab in enumerate(groups):
        cx = ml + gw * (g + 0.5)
        out.append(text(cx, mt + ph + 18, lab, 12, "middle", INK))
        for k, s in enumerate(series):
            v = s["values"][g]
            if v is None:
                continue
            x = cx - bw * len(series) / 2 + k * bw
            out.append(f'<rect x="{x:.1f}" y="{fy(v):.1f}" width="{bw-3:.1f}" height="{mt+ph-fy(v):.1f}" '
                       f'fill="{s["color"]}" rx="2"/>')
            out.append(text(x + (bw - 3) / 2, fy(v) - 4, value_fmt(v), 10, "middle", INK))
    for k, s in enumerate(series):
        lx = ml + 10 + k * 190
        out.append(f'<rect x="{lx}" y="{height-14}" width="12" height="10" fill="{s["color"]}"/>')
        out.append(text(lx + 17, height - 5, s["label"], 11, "start", INK))
    out.append(text(12, mt + ph / 2, ylabel, 11, "middle", MUTED, extra=f'transform="rotate(-90 12 {mt+ph/2})"'))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">'
            + "\n".join(out) + "</svg>")
