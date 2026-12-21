"""Export the app's extracted (and edited) financial data to an Excel workbook."""

import io
from datetime import date

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1D4ED8")
HEADER_FONT = Font(bold=True, color="FFFFFF")


def _sheet_name(title: str, used: set[str]) -> str:
    base = "".join(c for c in title if c not in "[]:*?/\\")[:31] or "Sheet"
    name, i = base, 2
    while name in used:
        name = f"{base[:28]}~{i}"
        i += 1
    used.add(name)
    return name


def _style(ws, money_cols: list[int], pct_cols: list[int], header_row: int) -> None:
    for cell in ws[header_row]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    for row in ws.iter_rows(min_row=header_row + 1):
        for cell in row:
            if cell.column in money_cols:
                cell.number_format = "#,##0;(#,##0)"
            elif cell.column in pct_cols:
                cell.number_format = "+0.0%;-0.0%"
    for col in ws.columns:
        width = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(width + 2, 10), 60)
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)


def build_excel(report_name: str, tables: list[dict], sections: list[dict], messages: list[dict]) -> bytes:
    """tables: [{"title", "df", "unit", "current", "prior"}]; sections as recorded for the PDF."""
    buf = io.BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        # Summary: the headline metrics shown above each chart group.
        summary = pd.DataFrame(
            [{"Section": s["title"], "Metric": l, "Value": v, "Change": d or ""}
             for s in sections for l, v, d in s["metrics"]],
            columns=["Section", "Metric", "Value", "Change"],
        )
        name = _sheet_name("Summary", used)
        summary.to_excel(xw, sheet_name=name, index=False, startrow=3)
        ws = xw.sheets[name]
        ws["A1"] = "Financial report analysis"
        ws["A1"].font = Font(bold=True, size=14)
        ws["A2"] = (f"{report_name} · exported {date.today():%B %d, %Y}. Figures were extracted by an "
                    "AI model and may have been edited; verify against the source.")
        ws["A2"].font = Font(italic=True, color="6B7280")
        _style(ws, [], [], header_row=4)

        # One sheet per data table, with change columns as live Excel formulas.
        for t in tables:
            df = t["df"].dropna(how="all").copy()
            if df.empty:
                continue
            cur, prior = t["current"], t["prior"]
            df = df.rename(columns={"side": "Side", "name": "Line", "current": cur, "prior": prior})
            name = _sheet_name(t["title"], used)
            df.to_excel(xw, sheet_name=name, index=False, startrow=1)
            ws = xw.sheets[name]
            ws["A1"] = f"{t['title']} ({t['unit']})"
            ws["A1"].font = Font(bold=True, size=12)
            cols = list(df.columns)
            c_cur = get_column_letter(cols.index(cur) + 1)
            c_pri = get_column_letter(cols.index(prior) + 1)
            n = len(cols)
            ws.cell(row=2, column=n + 1, value="Change")
            ws.cell(row=2, column=n + 2, value="% change")
            for r in range(3, len(df) + 3):
                ws.cell(row=r, column=n + 1, value=f'=IF(OR({c_cur}{r}="",{c_pri}{r}=""),"",{c_cur}{r}-{c_pri}{r})')
                ws.cell(row=r, column=n + 2,
                        value=f'=IF(OR({c_cur}{r}="",{c_pri}{r}="",{c_pri}{r}=0),"",{c_cur}{r}/ABS({c_pri}{r})-1)')
            _style(ws, money_cols=[cols.index(cur) + 1, cols.index(prior) + 1, n + 1],
                   pct_cols=[n + 2], header_row=2)

        if messages:
            qa = pd.DataFrame([{"Role": "You" if m["role"] == "user" else "Analyst", "Message": m["content"]}
                               for m in messages])
            name = _sheet_name("Analyst Q&A", used)
            qa.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            _style(ws, [], [], header_row=1)
            ws.column_dimensions["B"].width = 100
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
    return buf.getvalue()
