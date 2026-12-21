"""Build a PDF report from the app's metrics, charts and conversation."""

import html
from datetime import date

import altair as alt
import markdown_it
import pymupdf
import vl_convert as vlc

CSS = """
* { font-family: sans-serif; }
body { font-size: 10pt; color: #111827; }
h1 { font-size: 20pt; margin-bottom: 2pt; }
h2 { font-size: 14pt; color: #1d4ed8; margin-top: 14pt; border-bottom: 1px solid #cbd5e1; }
h3 { font-size: 11pt; }
.sub { color: #6b7280; font-size: 9pt; }
table { border-collapse: collapse; margin: 6pt 0; }
td, th { border: 1px solid #cbd5e1; padding: 3pt 6pt; font-size: 9pt; text-align: left; }
th { background-color: #f1f5f9; }
.q { font-weight: bold; margin-top: 8pt; }
"""


SCALE = 2
MAX_WIDTH = 495  # points of usable A4 width


def chart_png(chart) -> tuple[bytes, float, float]:
    """Render at a consistent size; return (png, display width in points)."""
    faceted = getattr(getattr(chart, "encoding", None), "column", None) not in (None, alt.Undefined)
    if not faceted:
        chart = chart.properties(width=420, height=240)
    png = vlc.vegalite_to_png(chart.to_json(), scale=SCALE)
    pix = pymupdf.Pixmap(png)
    width = min(pix.width / SCALE * 0.75, MAX_WIDTH)
    return png, width, width * pix.height / pix.width


class _Writer:
    """Places HTML blocks and images top-to-bottom, starting new pages as needed."""

    MARGIN = 50

    def __init__(self):
        self.doc = pymupdf.open()
        self._new_page()

    def _new_page(self):
        self.page = self.doc.new_page(width=595, height=842)
        self.y = self.MARGIN

    def _room(self) -> pymupdf.Rect:
        return pymupdf.Rect(self.MARGIN, self.y, 595 - self.MARGIN, 842 - self.MARGIN)

    def html(self, fragment: str, gap: float = 4, keep: float = 0):
        """keep: room needed below this block (e.g. a heading's first chart) to stay on this page."""
        if keep and self.y + keep > 842 - self.MARGIN and self.y > self.MARGIN:
            self._new_page()
        rect = self._room()
        spare, _ = self.page.insert_htmlbox(rect, fragment, css=CSS, scale_low=1)
        if spare < 0 and self.y > self.MARGIN:  # didn't fit: retry on a fresh page
            self._new_page()
            rect = self._room()
            spare, _ = self.page.insert_htmlbox(rect, fragment, css=CSS, scale_low=0)
        self.y = rect.y1 - max(spare, 0) + gap

    def image(self, png: bytes, width: float, height: float, gap: float = 10):
        if self.y + height > 842 - self.MARGIN:
            self._new_page()
        x0 = self.MARGIN
        self.page.insert_image(pymupdf.Rect(x0, self.y, x0 + width, self.y + height), stream=png)
        self.y += height + gap

    def tobytes(self) -> bytes:
        return self.doc.tobytes(garbage=4, deflate=True, deflate_images=True)


def build_pdf(report_name: str, sections: list[dict], messages: list[dict]) -> bytes:
    """sections: [{"title", "metrics": [(label, value, delta)], "charts": [altair charts]}]."""
    md = markdown_it.MarkdownIt().enable("table")
    w = _Writer()
    w.html(
        "<h1>Financial report analysis</h1>"
        f"<p class='sub'>{html.escape(report_name)} · generated {date.today():%B %d, %Y}. "
        "Figures were extracted by an AI model and may have been edited; verify against the source.</p>"
    )
    for sec in sections:
        if not sec["metrics"] and not sec["charts"]:
            continue
        w.html(f"<h2>{html.escape(sec['title'])}</h2>", keep=260)
        if sec["metrics"]:
            rows = "".join(
                f"<tr><td>{html.escape(str(l))}</td><td>{html.escape(str(v))}</td>"
                f"<td>{html.escape(str(d or ''))}</td></tr>"
                for l, v, d in sec["metrics"]
            )
            w.html(f"<table><tr><th>Metric</th><th>Value</th><th>Change</th></tr>{rows}</table>", gap=10)
        for chart in sec["charts"]:
            w.image(*chart_png(chart))
    if messages:
        w.html("<h2>Analyst Q&amp;A</h2>", keep=120)
        for m in messages:
            if m["role"] == "user":
                w.html(f"<p class='q'>Q: {html.escape(m['content'])}</p>")
            else:
                w.html(md.render(m["content"]), gap=8)
    return w.tobytes()
