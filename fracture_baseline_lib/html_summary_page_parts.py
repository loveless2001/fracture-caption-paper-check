"""Building blocks of the HTML summary page: the stylesheet, bar rows with an interval, and embedded pictures.

Same look as the earlier summary page of the sheet-music experiments (same tokens and bar lists).
Numbers are written the Vietnamese way (decimal comma).
"""

import base64
import io
from pathlib import Path

STYLE = """
  /* Layout: one reading column of 860px; cards hold charts and tables; bar lists share one 0..1 scale with a mark at 0.5 */
  :root {
    color-scheme: light;
    --plane: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
    --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
    --series-1: #257de0; --series-2: #f47230;
    --good: #0aac23; --warning: #fbb315; --critical: #dc3c3d;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --plane: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
      --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
      --series-1: #338ced; --series-2: #e76624;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --plane: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--plane); color: var(--ink);
         font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 1.9rem; line-height: 1.25; margin: 0 0 8px; text-wrap: balance; }
  h2 { font-size: 1.35rem; line-height: 1.3; margin: 48px 0 8px; text-wrap: balance; }
  h3 { font-size: 1.05rem; margin: 24px 0 6px; }
  p { margin: 8px 0; }
  .lede { color: var(--ink-2); font-size: 1.05rem; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin: 16px 0; }
  code { font-family: ui-monospace, "Cascadia Mono", Menlo, Consolas, monospace; font-size: 0.92em; }
  small, .cap { color: var(--ink-2); font-size: 0.88rem; }
  ul, ol { padding-left: 20px; margin: 8px 0; }
  li { margin: 4px 0; }

  .tiers { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }
  .tier { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .tier .step { color: var(--ink-2); font-size: 0.85rem; }
  .tier .name { font-weight: 600; margin: 2px 0 8px; }
  .tier .num { font-size: 2rem; font-weight: 650; line-height: 1.1; font-variant-numeric: tabular-nums; }
  .tier .what { color: var(--ink-2); font-size: 0.88rem; margin-top: 4px; }
  .status { display: inline-flex; align-items: center; gap: 6px; font-size: 0.88rem; font-weight: 600; margin-top: 10px; }
  .status i { font-style: normal; width: 20px; height: 20px; border-radius: 50%; color: #fff;
              display: inline-flex; align-items: center; justify-content: center; font-size: 0.8rem; }
  .ok i { background: var(--good); } .bad i { background: var(--critical); } .mid i { background: var(--warning); color: #0b0b0b; }
  @media (max-width: 680px) { .tiers { grid-template-columns: 1fr; } }

  .flow { display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; margin: 12px 0; }
  .flow div { flex: 1 1 130px; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 0.9rem; background: var(--plane); }
  .flow div b { display: block; }

  /* Bar lists: one scale from 0 to 1; the mark in the middle is 0.5 = knows nothing */
  .chart h3 { margin-top: 0; }
  .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; color: var(--ink-2); font-size: 0.88rem; margin: 6px 0 10px; }
  .legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; background: var(--c); }
  .legend .mark::before { width: 2px; height: 12px; border-radius: 0; background: var(--ink); vertical-align: -2px; }
  .row { display: grid; grid-template-columns: minmax(130px, 34%) 1fr 150px; gap: 10px; align-items: center; padding: 5px 0; }
  .row.gap { margin-top: 10px; }
  .row .lab { font-size: 0.92rem; line-height: 1.3; }
  .row .track { border-left: 1px solid var(--axis); height: 18px; position: relative;
                background: linear-gradient(to right, transparent calc(50% - 1px), var(--axis) calc(50% - 1px), var(--axis) calc(50% + 1px), transparent calc(50% + 1px)); }
  .row .bar { height: 18px; width: calc(var(--v) * 1%); background: var(--c, var(--series-1)); border-radius: 0 4px 4px 0; min-width: 2px; }
  .row .ci { position: absolute; top: 8px; height: 2px; left: calc(var(--lo) * 1%); width: calc((var(--hi) - var(--lo)) * 1%);
             background: var(--ink); box-shadow: 0 0 0 1px var(--surface); }
  .row .val { font-size: 0.92rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .row .val small { font-size: 0.82rem; }
  .row:hover .lab, .row:hover .val { font-weight: 600; }
  .s2 { --c: var(--series-2); }
  .row.plain .track { background: none; }        /* a plain share of a whole: no mark at one half */
  .row.muted { --c: var(--axis); }
  .scale { display: grid; grid-template-columns: minmax(130px, 34%) 1fr 150px; gap: 10px; color: var(--ink-2); font-size: 0.8rem; }
  .scale div { display: flex; justify-content: space-between; }
  @media (max-width: 560px) { .row, .scale { grid-template-columns: 1fr 128px; } .row .lab { grid-column: 1 / -1; } .scale span:first-child { display: none; } }

  table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
  th { color: var(--ink-2); font-weight: 600; }
  td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .scroll { overflow-x: auto; }

  figure { margin: 16px 0; }
  figure img { display: block; width: 100%; height: auto; background: #fff; border: 1px solid var(--border); border-radius: 8px; }
  figcaption { color: var(--ink-2); font-size: 0.88rem; margin-top: 6px; }
  .shots { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .shots figure { margin: 0; }
  @media (max-width: 680px) { .shots { grid-template-columns: 1fr; } }
  .takeaway { border-left: 3px solid var(--series-1); padding: 6px 0 6px 14px; margin: 14px 0; }
"""


def vn(value: float, digits: int = 2, sign: bool = False) -> str:
    """A number with a decimal comma."""
    return f"{value:{'+' if sign else ''}.{digits}f}".replace(".", ",").replace("-", "−")


def count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def bar_row(label: str, value: float, interval: list | None = None, second_series: bool = False, gap: bool = False, note: str = "") -> str:
    """One bar on the 0..1 scale, with its 95% interval as a thin line and the numbers at the right."""
    span = f'<i class="ci" style="--lo:{interval[0] * 100:.1f};--hi:{interval[1] * 100:.1f}"></i>' if interval else ""
    numbers = vn(value) + (f" <small>[{vn(interval[0])}–{vn(interval[1])}]</small>" if interval else "") + (f" <small>{note}</small>" if note else "")
    title = f"{label}: {vn(value, 3)}" + (f", khoảng 95% {vn(interval[0], 3)}–{vn(interval[1], 3)}" if interval else "")
    return (f'<div class="row{" s2" if second_series else ""}{" gap" if gap else ""}" title="{title}"><div class="lab">{label}</div>'
            f'<div class="track"><div class="bar" style="--v:{value * 100:.1f}"></div>{span}</div><div class="val">{numbers}</div></div>')


def share_row(label: str, share: float, muted: bool = False) -> str:
    """One bar for a share of a whole (0..100%), without the mark at one half."""
    return (f'<div class="row plain{" muted" if muted else ""}" title="{label}: {vn(100 * share, 1)}%"><div class="lab">{label}</div>'
            f'<div class="track"><div class="bar" style="--v:{share * 100:.1f}"></div></div><div class="val">{vn(100 * share, 0)}%</div></div>')


SCALE = '<div class="scale"><span></span><div><span>0</span><span>0,5 = đoán mò</span><span>1</span></div><span></span></div>'


def picture(path: Path, width: int = 640) -> str:
    """A PNG shrunk to `width` and embedded in the page as a data address."""
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
