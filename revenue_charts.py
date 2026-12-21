"""Extract a revenue breakdown from report text and chart it."""

import re

import altair as alt
import pandas as pd
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from financial_agent import chunk_text

CURRENT = "#2563eb"  # blue: current period
PRIOR = "#94a3b8"    # gray: prior period


class RevenueLine(BaseModel):
    name: str = Field(description="Revenue line, e.g. 'Advertising' or 'Reality Labs'")
    current: float = Field(description="Amount in the current period")
    prior: float | None = Field(None, description="Amount in the comparison period, if given")


class RevenueBreakdown(BaseModel):
    unit: str = Field(description="Unit of the amounts, e.g. 'USD millions'")
    current_period: str = Field(description="e.g. 'Q1 2024'")
    prior_period: str | None = Field(None, description="e.g. 'Q1 2023'")
    lines: list[RevenueLine] = Field(
        description="The most granular revenue lines that sum to total revenue. "
        "Exclude subtotals and the total itself."
    )


class Metric(BaseModel):
    current: float | None = Field(None, description="Amount in the current period")
    prior: float | None = Field(None, description="Amount in the comparison period")


class ProfitSummary(BaseModel):
    unit: str = Field(description="Unit of the amounts, e.g. 'USD millions'")
    current_period: str = Field(description="e.g. 'Q1 2024'")
    prior_period: str | None = Field(None, description="e.g. 'Q1 2023'")
    revenue: Metric = Field(description="Total revenue")
    gross_profit: Metric | None = Field(None, description="Gross profit, only if reported or derivable from cost of revenue")
    operating_income: Metric = Field(description="Income (loss) from operations")
    net_income: Metric = Field(description="Net income (loss)")
    segments: list[RevenueLine] = Field(
        default_factory=list,
        description="Operating income (loss) per reportable segment, if reported; losses negative",
    )


class CashFlowSummary(BaseModel):
    unit: str = Field(description="Unit of the amounts, e.g. 'USD millions'")
    current_period: str = Field(description="e.g. 'Q1 2024'")
    prior_period: str | None = Field(None, description="e.g. 'Q1 2023'")
    revenue: Metric | None = Field(None, description="Total revenue, for cash flow margin")
    operating_cash_flow: Metric = Field(description="Net cash provided by operating activities")
    capital_expenditures: Metric | None = Field(
        None, description="Capital expenditures as a POSITIVE number (purchases of property and "
        "equipment, plus principal payments on finance leases if the report includes them in capex)")
    free_cash_flow: Metric | None = Field(None, description="Free cash flow, if reported")
    share_repurchases: Metric | None = Field(None, description="Share buybacks as a POSITIVE number")
    dividends: Metric | None = Field(None, description="Dividends paid as a POSITIVE number")
    cash_and_investments: Metric | None = Field(
        None, description="Cash, cash equivalents and marketable securities at period end")


CASH_LINES = [
    ("Operating cash flow", "operating_cash_flow"), ("Capital expenditures", "capital_expenditures"),
    ("Free cash flow", "free_cash_flow"), ("Share repurchases", "share_repurchases"),
    ("Dividends", "dividends"), ("Cash & investments", "cash_and_investments"), ("Revenue", "revenue"),
]


class BalanceSheetSummary(BaseModel):
    unit: str = Field(description="Unit of the amounts, e.g. 'USD millions'")
    current_date: str = Field(description="Latest balance sheet date, e.g. 'Mar 31, 2024'")
    prior_date: str | None = Field(None, description="Comparison balance sheet date, e.g. 'Dec 31, 2023'")
    cash_and_investments: Metric = Field(description="Cash, cash equivalents and marketable securities combined")
    receivables: Metric | None = Field(None, description="Accounts receivable, net")
    property_and_equipment: Metric | None = Field(None, description="Property and equipment, net")
    goodwill_and_intangibles: Metric | None = Field(None, description="Goodwill plus intangible assets")
    total_current_assets: Metric | None = None
    total_assets: Metric
    total_current_liabilities: Metric | None = None
    debt: Metric | None = Field(None, description="Short- plus long-term debt (exclude lease liabilities)")
    total_liabilities: Metric
    total_equity: Metric = Field(description="Total stockholders' equity")


# (label, field, side); "Other ..." rows are derived so each side adds up to its total.
BALANCE_LINES = [
    ("Cash & investments", "cash_and_investments", "Assets"),
    ("Receivables", "receivables", "Assets"),
    ("Property & equipment", "property_and_equipment", "Assets"),
    ("Goodwill & intangibles", "goodwill_and_intangibles", "Assets"),
    ("Current liabilities", "total_current_liabilities", "Liabilities"),
    ("Debt", "debt", "Liabilities"),
    ("Equity", "total_equity", "Equity"),
    ("Total current assets", "total_current_assets", "Memo"),
]
BALANCE_COLORS = {
    "Cash & investments": "#1d4ed8", "Receivables": "#3b82f6", "Property & equipment": "#0d9488",
    "Goodwill & intangibles": "#5eead4", "Other assets": "#93c5fd",
    "Current liabilities": "#dc2626", "Debt": "#f97316", "Other liabilities": "#fca5a5",
    "Equity": "#7c3aed",
}


def _revenue_sections(text: str, k: int = 6, pattern: str = r"revenue|segment") -> str:
    chunks = chunk_text(text)
    scored = sorted(
        ((len(re.findall(pattern, c, re.I)), i) for i, c in enumerate(chunks)),
        reverse=True,
    )
    keep = sorted(i for s, i in scored[:k] if s > 0)
    return "\n---\n".join(chunks[i] for i in keep)


def extract_revenue(text: str, model: str) -> pd.DataFrame:
    llm = ChatGroq(model=model, temperature=0).with_structured_output(RevenueBreakdown)
    data: RevenueBreakdown = llm.invoke(
        "Extract the revenue breakdown from this financial report excerpt. Copy numbers "
        "exactly as reported.\n\n" + _revenue_sections(text)
    )
    df = pd.DataFrame([l.model_dump() for l in data.lines])
    df.attrs.update(unit=data.unit, current=data.current_period, prior=data.prior_period or "Prior")
    return df


def extract_profit(text: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (metrics df: name/current/prior, segment operating income df)."""
    llm = ChatGroq(model=model, temperature=0).with_structured_output(ProfitSummary)
    s: ProfitSummary = llm.invoke(
        "Extract the income statement summary from this financial report excerpt. Copy "
        "numbers exactly as reported; use negative numbers for losses.\n\n"
        + _revenue_sections(text, pattern=r"income|margin|profit|segment|revenue")
    )
    rows = [("Revenue", s.revenue), ("Gross profit", s.gross_profit),
            ("Operating income", s.operating_income), ("Net income", s.net_income)]
    metrics = pd.DataFrame(
        [{"name": n, "current": m.current, "prior": m.prior} for n, m in rows if m and m.current is not None]
    )
    segments = pd.DataFrame([l.model_dump() for l in s.segments], columns=["name", "current", "prior"])
    for df in (metrics, segments):
        df.attrs.update(unit=s.unit, current=s.current_period, prior=s.prior_period or "Prior")
    return metrics, segments


def _period_bars(long: pd.DataFrame, title: str, x_title: str, cur: str, prior: str, fmt: str):
    order = long["name"].drop_duplicates().tolist()
    return (
        alt.Chart(long, title=title)
        .mark_bar()
        .encode(
            y=alt.Y("name:N", sort=order, title=None),
            yOffset=alt.YOffset("period:N", sort=[prior, cur]),
            x=alt.X("value:Q", title=x_title, axis=alt.Axis(format=fmt)),
            color=alt.Color("period:N", scale=alt.Scale(domain=[prior, cur], range=[PRIOR, CURRENT]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["name", "period", alt.Tooltip("value:Q", format=fmt)],
        )
    )


def _to_long(df: pd.DataFrame, cur: str, prior: str) -> pd.DataFrame:
    long = df.melt(id_vars="name", value_vars=["prior", "current"], var_name="period").dropna()
    long["period"] = long["period"].map({"current": cur, "prior": prior})
    return long


def margins(metrics: pd.DataFrame) -> pd.DataFrame:
    """Margin of each profit line over revenue, for both periods."""
    rev = metrics.set_index("name").loc["Revenue"] if "Revenue" in set(metrics["name"]) else None
    if rev is None:
        return pd.DataFrame(columns=["name", "current", "prior"])
    out = metrics[metrics["name"] != "Revenue"].copy()
    out["name"] = out["name"].str.replace("income", "margin").str.replace("profit", "margin")
    out["current"] = out["current"] / rev["current"]
    out["prior"] = out["prior"] / rev["prior"] if rev["prior"] else None
    return out


def profit_charts(metrics: pd.DataFrame, segments: pd.DataFrame, unit: str, cur: str, prior: str):
    """Return (profit amounts bar, margins bar, segment operating income bar or None)."""
    metrics = metrics.dropna(subset=["name", "current"])
    profit = _period_bars(_to_long(metrics[metrics["name"] != "Revenue"], cur, prior),
                          f"Profit ({unit})", unit, cur, prior, ",.0f")
    margin = _period_bars(_to_long(margins(metrics), cur, prior),
                          "Margins (% of revenue)", "Margin", cur, prior, ".0%")
    seg = None
    segments = segments.dropna(subset=["name", "current"])
    if not segments.empty:
        seg = (
            alt.Chart(_to_long(segments, cur, prior), title=f"Operating income by segment ({unit})")
            .mark_bar()
            .encode(
                y=alt.Y("name:N", title=None),
                yOffset=alt.YOffset("period:N", sort=[prior, cur]),
                x=alt.X("value:Q", title=unit),
                color=alt.condition("datum.value < 0", alt.value("#dc2626"),
                                    alt.Color("period:N", scale=alt.Scale(domain=[prior, cur], range=[PRIOR, CURRENT]),
                                              legend=alt.Legend(title=None, orient="top"))),
                tooltip=["name", "period", alt.Tooltip("value:Q", format=",.0f")],
            )
        )
    return profit, margin, seg


def extract_cash_flow(text: str, model: str) -> pd.DataFrame:
    llm = ChatGroq(model=model, temperature=0).with_structured_output(CashFlowSummary)
    s: CashFlowSummary = llm.invoke(
        "Extract the cash flow summary from this financial report excerpt. Copy numbers "
        "exactly as reported; give outflows (capex, buybacks, dividends) as positive numbers.\n\n"
        + _revenue_sections(text, pattern=r"cash|capital expenditure|repurchase|dividend|free cash")
    )
    rows = []
    for label, field in CASH_LINES:
        m = getattr(s, field)
        if m and m.current is not None:
            rows.append({"name": label, "current": m.current, "prior": m.prior})
    df = pd.DataFrame(rows, columns=["name", "current", "prior"])
    # Derive FCF when the report doesn't state it.
    v = df.set_index("name")
    if "Free cash flow" not in v.index and {"Operating cash flow", "Capital expenditures"} <= set(v.index):
        fcf = v.loc["Operating cash flow"] - v.loc["Capital expenditures"]
        df.loc[len(df)] = {"name": "Free cash flow", **fcf.to_dict()}
    df.attrs.update(unit=s.unit, current=s.current_period, prior=s.prior_period or "Prior")
    return df


def cash_flow_charts(df: pd.DataFrame, unit: str, cur: str, prior: str):
    """Return (flows comparison bar, current-period cash waterfall or None)."""
    df = df.dropna(subset=["name", "current"])
    flows = df[df["name"].isin(["Operating cash flow", "Capital expenditures", "Free cash flow",
                                "Share repurchases", "Dividends"])]
    comparison = _period_bars(_to_long(flows, cur, prior), f"Cash flows ({unit})", unit, cur, prior, ",.0f")

    v = df.set_index("name")["current"]
    if "Operating cash flow" not in v:
        return comparison, None
    steps = [("Operating cash flow", v["Operating cash flow"])]
    steps += [(n, -v[n]) for n in ("Capital expenditures", "Share repurchases", "Dividends") if n in v]
    rows, running = [], 0.0
    for name, amt in steps:
        rows.append({"name": name, "start": running, "end": running + amt, "amount": amt})
        running += amt
    rows.append({"name": "Net after returns", "start": 0.0, "end": running, "amount": running})
    wf = pd.DataFrame(rows)
    wf["kind"] = ["Inflow"] + ["Outflow"] * (len(wf) - 2) + ["Net"]
    waterfall = (
        alt.Chart(wf, title=f"Where {cur} operating cash went ({unit})")
        .mark_bar()
        .encode(
            x=alt.X("name:N", sort=None, title=None, axis=alt.Axis(labelAngle=-25, labelLimit=140)),
            y=alt.Y("start:Q", title=unit),
            y2="end:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["Inflow", "Outflow", "Net"],
                                                      range=["#16a34a", "#dc2626", CURRENT]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["name", alt.Tooltip("amount:Q", format=",.0f")],
        )
    )
    return comparison, waterfall


def extract_balance_sheet(text: str, model: str) -> pd.DataFrame:
    llm = ChatGroq(model=model, temperature=0).with_structured_output(BalanceSheetSummary)
    s: BalanceSheetSummary = llm.invoke(
        "Extract the balance sheet summary from this financial report excerpt. Copy numbers "
        "exactly as reported; add lines together where a field combines them.\n\n"
        + _revenue_sections(text, pattern=r"assets|liabilities|equity|balance sheet|debt")
    )
    rows = []
    for label, field, side in BALANCE_LINES:
        m = getattr(s, field)
        if m and m.current is not None:
            rows.append({"side": side, "name": label, "current": m.current, "prior": m.prior})
    df = pd.DataFrame(rows, columns=["side", "name", "current", "prior"])
    # Plug "Other" rows so the stacks add up to the reported totals.
    for side, total, other in (("Assets", s.total_assets, "Other assets"),
                               ("Liabilities", s.total_liabilities, "Other liabilities")):
        part = df[df["side"] == side]
        plug = {"current": total.current - part["current"].sum(),
                "prior": total.prior - part["prior"].fillna(0).sum() if total.prior is not None else None}
        df.loc[len(df)] = {"side": side, "name": other, **plug}
    df.attrs.update(unit=s.unit, current=s.current_date, prior=s.prior_date or "Prior")
    return df


def balance_ratios(df: pd.DataFrame) -> dict[str, tuple[float | None, float | None]]:
    """Key ratios as {name: (current, prior)}."""
    df = df.dropna(subset=["name"])
    v = df.set_index("name")[["current", "prior"]]
    side = df.groupby("side")[["current", "prior"]].sum(min_count=1)
    get = lambda n, c: v.loc[n, c] if n in v.index and pd.notna(v.loc[n, c]) else None
    out = {}
    for c in ("current", "prior"):
        liab = side.loc["Liabilities", c] if "Liabilities" in side.index else None
        eq = get("Equity", c)
        ca, cl, debt, cash = (get("Total current assets", c), get("Current liabilities", c),
                              get("Debt", c), get("Cash & investments", c))
        out.setdefault("Current ratio", []).append(ca / cl if ca and cl else None)
        out.setdefault("Debt to equity", []).append(debt / eq if debt is not None and eq else None)
        out.setdefault("Liabilities to equity", []).append(liab / eq if liab and eq else None)
        out.setdefault("Net cash", []).append(cash - (debt or 0) if cash is not None else None)
    return {k: tuple(x) for k, x in out.items()}


def balance_chart(df: pd.DataFrame, unit: str, cur: str, prior: str):
    """Stacked bars: what the company owns vs how it is funded, on both dates."""
    df = df[df["side"] != "Memo"].dropna(subset=["name", "current"])
    long = _to_long(df[["name", "current", "prior"]], cur, prior).merge(df[["name", "side"]], on="name")
    long["bar"] = long["side"].map({"Assets": "Assets"}).fillna("Liabilities & equity")
    names = [n for n in BALANCE_COLORS if n in set(long["name"])] + \
            [n for n in long["name"].unique() if n not in BALANCE_COLORS]
    colors = [BALANCE_COLORS.get(n, "#9ca3af") for n in names]
    long["order"] = long["name"].map({n: i for i, n in enumerate(names)})
    return (
        alt.Chart(long, title=f"Balance sheet ({unit})")
        .mark_bar()
        .encode(
            x=alt.X("bar:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("sum(value):Q", title=unit),
            color=alt.Color("name:N", scale=alt.Scale(domain=names, range=colors),
                            legend=alt.Legend(title=None)),
            order=alt.Order("order:Q", sort="descending"),
            column=alt.Column("period:N", sort=[prior, cur], title=None),
            tooltip=["period", "name", alt.Tooltip("value:Q", format=",.0f")],
        )
        .properties(width=180)
    )


def charts(df: pd.DataFrame, unit: str, cur: str, prior: str):
    """Return (comparison bar, share donut, YoY growth bar) charts."""
    df = df.dropna(subset=["name", "current"])
    order = df.sort_values("current", ascending=False)["name"].tolist()

    long = df.melt(id_vars="name", value_vars=["prior", "current"], var_name="period").dropna()
    long["period"] = long["period"].map({"current": cur, "prior": prior})
    comparison = (
        alt.Chart(long, title=f"Revenue by line ({unit})")
        .mark_bar()
        .encode(
            y=alt.Y("name:N", sort=order, title=None),
            yOffset=alt.YOffset("period:N", sort=[prior, cur]),
            x=alt.X("value:Q", title=unit),
            color=alt.Color("period:N", scale=alt.Scale(domain=[prior, cur], range=[PRIOR, CURRENT]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["name", "period", alt.Tooltip("value:Q", format=",.0f")],
        )
    )

    share = df.assign(pct=df["current"] / df["current"].sum())
    donut = (
        alt.Chart(share, title=f"Share of {cur} revenue")
        .mark_arc(innerRadius=60, stroke="white")
        .encode(
            theta="current:Q",
            color=alt.Color("name:N", sort=order, legend=alt.Legend(title=None)),
            tooltip=["name", alt.Tooltip("current:Q", format=",.0f"), alt.Tooltip("pct:Q", format=".1%")],
        )
    )

    growth = df.dropna(subset=["prior"]).query("prior != 0")
    growth = growth.assign(yoy=growth["current"] / growth["prior"] - 1)
    yoy = (
        alt.Chart(growth, title=f"Growth, {prior} → {cur}")
        .mark_bar(color=CURRENT)
        .encode(
            y=alt.Y("name:N", sort="-x", title=None),
            x=alt.X("yoy:Q", axis=alt.Axis(format="%"), title="Change"),
            tooltip=["name", alt.Tooltip("yoy:Q", format="+.1%")],
        )
    )
    return comparison, donut, yoy
