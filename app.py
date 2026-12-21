"""Streamlit UI for the Financial Report Analyzer.

Run:  streamlit run app.py
"""

import hashlib
import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import pymupdf
import httpx
import streamlit as st

from financial_agent import build_agent
import pandas as pd

from excel_export import build_excel
from report_pdf import build_pdf
from revenue_charts import balance_chart, balance_ratios, cash_flow_charts, charts, extract_balance_sheet, extract_cash_flow, extract_profit, extract_revenue, margins, profit_charts

st.set_page_config(page_title="Financial Report Analyzer", page_icon="📊", layout="wide")

QUICK_QUESTIONS = [
    "Summarize this quarter's financial performance.",
    "What was total revenue and how did it change year over year?",
    "What are the operating margin and net income?",
    "What guidance did the company give for next quarter?",
]

PREFERRED_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "moonshotai/kimi-k2-instruct"]
NON_CHAT = ("whisper", "tts", "guard", "playai", "orpheus", "embed", "distil")


@st.cache_data(ttl=3600, show_spinner=False)
def groq_chat_models(key: str) -> tuple[list[str], str | None]:
    """Chat models this key can use, from Groq's model list (cached for an hour)."""
    if not key:
        return [], None
    try:
        r = httpx.get("https://api.groq.com/openai/v1/models",
                      headers={"Authorization": f"Bearer {key}"}, timeout=15)
        r.raise_for_status()
    except Exception as e:
        return [], str(e)
    ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
    return sorted(i for i in ids if not any(t in i.lower() for t in NON_CHAT)), None


# ---------- Sidebar: setup ----------
with st.sidebar:
    st.header("Setup")
    api_key = st.text_input(
        "Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password",
        help="Get one at console.groq.com",
    )
    models, models_error = groq_chat_models(api_key.strip().strip("\"'").strip())
    if models_error:
        st.caption(f"⚠️ Couldn't list Groq models: {models_error}")
    preferred = next((m for m in PREFERRED_MODELS if m in models), None)
    model = st.selectbox(
        "Model", models or PREFERRED_MODELS,
        index=(models or PREFERRED_MODELS).index(preferred) if preferred else 0,
        help="Models your Groq key can use right now. Larger models give better analysis; smaller ones are faster.",
    )
    uploaded = st.file_uploader("Financial report (PDF)", type="pdf")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

st.title("📊 Financial Report Analyzer")

if not uploaded:
    st.info("Upload a financial report PDF in the sidebar to begin.")
    st.stop()
if not api_key:
    st.warning("Enter your Groq API key in the sidebar.")
    st.stop()

api_key = api_key.strip().strip("\"'").strip()  # pasted keys often carry spaces/quotes
if not api_key.startswith("gsk_"):
    st.error("That doesn't look like a Groq API key: Groq keys start with `gsk_`. "
             "Copy it again from console.groq.com/keys.")
    st.stop()
os.environ["GROQ_API_KEY"] = api_key
os.environ["GROQ_MODEL"] = model

# ---------- Load report & build agent (once per file/model) ----------
pdf_bytes = uploaded.getvalue()
key = hashlib.md5(pdf_bytes).hexdigest() + model + api_key[-4:]
if st.session_state.get("agent_key") != key:
    with st.spinner("Extracting text from the report..."):
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            pages = doc.page_count
            text = "\n".join(f"[Page {i + 1}]\n{p.get_text()}" for i, p in enumerate(doc))
    import financial_agent
    financial_agent.MODEL = model
    st.session_state.agent = build_agent(text)
    st.session_state.agent_key = key
    st.session_state.report_info = (uploaded.name, pages, len(text))
    st.session_state.report_text = text
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())
    for k in ("revenue_df", "profit_df", "segment_df", "cash_df", "balance_df", "pdf_report"):
        st.session_state.pop(k, None)

name, pages, chars = st.session_state.report_info
c1, c2, c3 = st.columns(3)
c1.metric("Report", name)
c2.metric("Pages", pages)
c3.metric("Characters extracted", f"{chars:,}")

with st.expander("View extracted text"):
    st.text_area("Report text", st.session_state.report_text, height=300, label_visibility="collapsed")

# ---------- Revenue charts ----------
# ---------- Helpers that display and also record for the PDF export ----------
REPORT: list[dict] = []
TABLES: list[dict] = []  # edited data tables, for the Excel export


def rec_section(title: str) -> None:
    st.subheader(title)
    REPORT.append({"title": title, "metrics": [], "charts": []})


def rec_metric(target, label, value, delta=None, **kw) -> None:
    target.metric(label, value, delta, **kw)
    REPORT[-1]["metrics"].append((label, value, delta))


def rec_table(title, df, unit, cur, prior) -> None:
    TABLES.append({"title": title, "df": df, "unit": unit, "current": cur, "prior": prior})


def rec_chart(target, chart, stretch: bool = True) -> None:
    target.altair_chart(chart, use_container_width=stretch)
    REPORT[-1]["charts"].append(chart)


# ---------- Extract everything at once ----------
EXTRACTORS = {  # session key(s) -> (label, function)
    ("revenue_df",): ("revenue", extract_revenue),
    ("profit_df", "segment_df"): ("profit & margins", extract_profit),
    ("cash_df",): ("cash flow", extract_cash_flow),
    ("balance_df",): ("balance sheet", extract_balance_sheet),
}
missing = {keys: v for keys, v in EXTRACTORS.items() if keys[0] not in st.session_state}
if st.button("📊 Extract all charts", type="primary", disabled=not missing):
    text = st.session_state.report_text
    with st.status("Extracting financial data...", expanded=True) as status:
        # Run the extractions in parallel; session state is written back on this thread.
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            futures = {pool.submit(fn, text, model): (keys, label) for keys, (label, fn) in missing.items()}
            failed = []
            for fut in as_completed(futures):
                keys, label = futures[fut]
                try:
                    result = fut.result()
                    for k, v in zip(keys, result if len(keys) > 1 else (result,)):
                        st.session_state[k] = v
                    st.write(f"✅ {label.capitalize()}")
                except Exception as e:
                    failed.append(label)
                    st.write(f"❌ {label.capitalize()}: {e}")
        status.update(label="Some extractions failed; retry them with their own buttons below."
                      if failed else "All charts ready.",
                      state="error" if failed else "complete", expanded=bool(failed))

rec_section("Revenue breakdown")
if st.button("📈 Extract revenue breakdown", disabled="revenue_df" in st.session_state):
    with st.spinner("Reading revenue tables..."):
        try:
            st.session_state.revenue_df = extract_revenue(st.session_state.report_text, model)
        except Exception as e:
            st.error(f"Could not extract revenue: {e}")

if "revenue_df" in st.session_state:
    src = st.session_state.revenue_df
    unit, cur, prior = src.attrs["unit"], src.attrs["current"], src.attrs["prior"]
    st.caption(f"Extracted by the model; check against the report and edit if needed. Amounts in {unit}.")
    df = st.data_editor(
        src, num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={"name": "Revenue line", "current": cur, "prior": prior},
    )
    rec_table("Revenue", df, unit, cur, prior)
    total_cur, total_prior = df["current"].sum(), df["prior"].sum()
    m1, m2, m3 = st.columns(3)
    rec_metric(m1, f"Total revenue, {cur}", f"{total_cur:,.0f}")
    rec_metric(m2, f"Total revenue, {prior}", f"{total_prior:,.0f}" if total_prior else "n/a")
    if total_prior:
        rec_metric(m3, "Change", f"{total_cur / total_prior - 1:+.1%}")
    comparison, donut, yoy = charts(df, unit, cur, prior)
    left, right = st.columns(2)
    rec_chart(left, comparison)
    rec_chart(right, donut)
    rec_chart(st, yoy)

# ---------- Profit & margin charts ----------
rec_section("Profit & margins")
if st.button("💰 Extract profit & margins", disabled="profit_df" in st.session_state):
    with st.spinner("Reading income statement..."):
        try:
            st.session_state.profit_df, st.session_state.segment_df = extract_profit(
                st.session_state.report_text, model)
        except Exception as e:
            st.error(f"Could not extract profit figures: {e}")

if "profit_df" in st.session_state:
    src = st.session_state.profit_df
    unit, cur, prior = src.attrs["unit"], src.attrs["current"], src.attrs["prior"]
    st.caption(f"Extracted by the model; check and edit if needed. Amounts in {unit}; losses negative.")
    cfg = {"name": "Line", "current": cur, "prior": prior}
    e1, e2 = st.columns(2)
    pdf = e1.data_editor(src, num_rows="dynamic", use_container_width=True, hide_index=True,
                         column_config=cfg, key="profit_editor")
    sdf = e2.data_editor(st.session_state.segment_df, num_rows="dynamic", use_container_width=True,
                         hide_index=True, column_config={**cfg, "name": "Segment"}, key="segment_editor")
    rec_table("Profit", pdf, unit, cur, prior)
    rec_table("Segment operating income", sdf, unit, cur, prior)
    mdf = margins(pdf.dropna(subset=["name", "current"]))
    if not mdf.empty:
        cols = st.columns(len(mdf))
        for col, row in zip(cols, mdf.itertuples()):
            delta = (f"{(row.current - row.prior) * 100:+.1f} pts vs {prior}"
                     if pd.notna(row.prior) else None)
            rec_metric(col, row.name, f"{row.current:.1%}", delta)
    profit, margin, seg = profit_charts(pdf, sdf, unit, cur, prior)
    left, right = st.columns(2)
    rec_chart(left, profit)
    rec_chart(right, margin)
    if seg is not None:
        rec_chart(st, seg)

# ---------- Cash flow charts ----------
rec_section("Cash flow")
if st.button("💵 Extract cash flow", disabled="cash_df" in st.session_state):
    with st.spinner("Reading cash flow statement..."):
        try:
            st.session_state.cash_df = extract_cash_flow(st.session_state.report_text, model)
        except Exception as e:
            st.error(f"Could not extract cash flow: {e}")

if "cash_df" in st.session_state:
    src = st.session_state.cash_df
    unit, cur, prior = src.attrs["unit"], src.attrs["current"], src.attrs["prior"]
    st.caption(f"Extracted by the model; check and edit if needed. Amounts in {unit}; "
               "outflows (capex, buybacks, dividends) entered as positive numbers.")
    cdf = st.data_editor(src, num_rows="dynamic", use_container_width=True, hide_index=True,
                         column_config={"name": "Line", "current": cur, "prior": prior}, key="cash_editor")
    rec_table("Cash flow", cdf, unit, cur, prior)
    v = cdf.dropna(subset=["name"]).set_index("name")
    tiles = []
    for label in ("Operating cash flow", "Free cash flow", "Cash & investments"):
        if label in v.index and pd.notna(v.loc[label, "current"]):
            c, p = v.loc[label, "current"], v.loc[label, "prior"]
            tiles.append((label, f"{c:,.0f}", f"{c / p - 1:+.1%} vs {prior}" if pd.notna(p) and p else None))
    if {"Free cash flow", "Revenue"} <= set(v.index):
        fc, rc = v.loc["Free cash flow"], v.loc["Revenue"]
        cur_m = fc["current"] / rc["current"]
        delta = (f"{(cur_m - fc['prior'] / rc['prior']) * 100:+.1f} pts vs {prior}"
                 if pd.notna(fc["prior"]) and pd.notna(rc["prior"]) and rc["prior"] else None)
        tiles.append(("FCF margin", f"{cur_m:.1%}", delta))
    for col, (label, value, delta) in zip(st.columns(max(len(tiles), 1)), tiles):
        rec_metric(col, label, value, delta)
    flows, waterfall = cash_flow_charts(cdf, unit, cur, prior)
    left, right = st.columns(2)
    rec_chart(left, flows)
    if waterfall is not None:
        rec_chart(right, waterfall)

# ---------- Balance sheet chart ----------
rec_section("Balance sheet")
if st.button("🏦 Extract balance sheet", disabled="balance_df" in st.session_state):
    with st.spinner("Reading balance sheet..."):
        try:
            st.session_state.balance_df = extract_balance_sheet(st.session_state.report_text, model)
        except Exception as e:
            st.error(f"Could not extract balance sheet: {e}")

if "balance_df" in st.session_state:
    src = st.session_state.balance_df
    unit, cur, prior = src.attrs["unit"], src.attrs["current"], src.attrs["prior"]
    st.caption(f"Extracted by the model; check and edit if needed. Amounts in {unit}. "
               "'Other' rows make each side add up to the reported totals; 'Memo' rows are used only for ratios.")
    bdf = st.data_editor(
        src, num_rows="dynamic", use_container_width=True, hide_index=True, key="balance_editor",
        column_config={"side": st.column_config.SelectboxColumn(
                           "Side", options=["Assets", "Liabilities", "Equity", "Memo"]),
                       "name": "Line", "current": cur, "prior": prior},
    )
    rec_table("Balance sheet", bdf, unit, cur, prior)
    ratios = balance_ratios(bdf)
    for col, (label, (c, p)) in zip(st.columns(len(ratios)), ratios.items()):
        if c is None:
            rec_metric(col, label, "n/a")
            continue
        money = label == "Net cash"
        value = f"{c:,.0f}" if money else f"{c:.2f}×"
        delta = None
        if p is not None:
            delta = f"{c - p:+,.0f} vs {prior}" if money else f"{c - p:+.2f} vs {prior}"
        rec_metric(col, label, value, delta,
                   delta_color="normal" if label in ("Current ratio", "Net cash") else "inverse")
    rec_chart(st, balance_chart(bdf, unit, cur, prior), stretch=False)

# ---------- Export PDF report / Excel data ----------
if any(sec["charts"] for sec in REPORT):
    st.divider()
    b1, b2, b3 = st.columns([1, 1, 2])
    b2.download_button(
        "📗 Export data as Excel", build_excel(name, TABLES, REPORT, st.session_state.messages),
        file_name=f"{os.path.splitext(name)[0]}-data.xlsx", use_container_width=True,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    if b1.button("📄 Export charts as PDF report", use_container_width=True):
        with st.spinner("Rendering charts and building PDF..."):
            try:
                st.session_state.pdf_report = build_pdf(name, REPORT, st.session_state.messages)
            except Exception as e:
                st.error(f"Could not build the PDF: {e}")
    if "pdf_report" in st.session_state:
        b3.download_button(
            "⬇️ Download PDF", st.session_state.pdf_report, type="primary",
            file_name=f"{os.path.splitext(name)[0]}-analysis.pdf", mime="application/pdf",
        )
        b3.caption("Reflects the charts and edits at the time you clicked Export; click again after changes.")

st.subheader("Quick analysis")
cols = st.columns(len(QUICK_QUESTIONS))
pending = None
for col, q in zip(cols, QUICK_QUESTIONS):
    if col.button(q, use_container_width=True):
        pending = q

# ---------- Chat ----------
st.subheader("Chat with the analyst")
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about revenue, margins, trends...") or pending
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing..."):
            try:
                result = st.session_state.agent.invoke(
                    {"messages": [("user", prompt)]},
                    {"configurable": {"thread_id": st.session_state.thread_id}},
                )
                answer = result["messages"][-1].content
            except Exception as e:  # show API/model errors in the UI
                answer = f"**Error:** {e}"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

if st.session_state.messages:
    transcript = "\n\n".join(
        f"**{'You' if m['role'] == 'user' else 'Analyst'}:** {m['content']}"
        for m in st.session_state.messages
    )
    st.download_button("Download analysis (Markdown)", transcript, file_name="analysis.md")
