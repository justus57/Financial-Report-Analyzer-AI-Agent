# Financial Report Analyzer AI Agent (LangChain + Groq)

Extracts text from a financial report PDF and runs a conversational agent that
summarizes revenue trends, key metrics and insights, and remembers earlier questions.

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financial-report-analyzer-ai-agent-jkasyoki.streamlit.app/)

**Live app:** https://financial-report-analyzer-ai-agent-jkasyoki.streamlit.app/ (bring your own [Groq API key](https://console.groq.com/keys))

## Demo

Load a report, extract every chart in one click, then review revenue, profit, cash flow and the balance sheet.

![Demo: extracting and browsing all charts for Meta's Q1 2024 report](docs/demo.gif)

## Screenshots

Analyzing [Meta's Q1 2024 earnings release](reports/Meta-Q1-2024-Earnings.pdf).

**Overview and revenue breakdown:** report details, one-click extraction, and revenue by line, share and growth.

![Overview and revenue breakdown](docs/screenshots/overview.png)

**Profit & margins:** operating and net margins, with operating income by segment (losses in red).

![Profit and margins](docs/screenshots/profit-margins.png)

**Cash flow:** headline cash metrics and where operating cash went.

![Cash flow](docs/screenshots/cash-flow.png)

**Balance sheet:** key ratios and what the company owns versus how it is funded.

![Balance sheet](docs/screenshots/balance-sheet.png)

## Setup

```powershell
pip install -r requirements.txt
$env:GROQ_API_KEY = "your-key"        # get one at console.groq.com
python financial_agent.py Meta-Q1-2024-Earnings.pdf
```

### Web UI

```powershell
python -m streamlit run app.py
```

Upload a PDF, paste your Groq key in the sidebar and pick a model (the list is loaded live from
Groq for your key). Then use the quick-analysis buttons, chat, extract charts, and export to PDF or Excel.

Optional (command line): set `GROQ_MODEL` to use a different Groq model (default `llama-3.3-70b-versatile`).

## Architecture

A look at the end-to-end system: how a PDF becomes answers, charts and reports.

### System overview

```mermaid
flowchart LR
    U([User]) -->|PDF + Groq key| UI[Streamlit UI<br/>app.py]
    UI -->|bytes| EX[PDF text extraction<br/>PyMuPDF]
    EX -->|page-tagged text| CH[Chunker<br/>chunk_text]

    subgraph Agent["Conversational agent (financial_agent.py)"]
        CH --> TOOL[analyze_financial_report<br/>keyword retrieval tool]
        REACT[LangGraph ReAct agent] <-->|tool calls| TOOL
        REACT <--> MEM[(MemorySaver<br/>conversation memory)]
    end

    subgraph Charts["Structured extraction (revenue_charts.py)"]
        CH --> SEL[Section selector<br/>regex scoring]
        SEL --> SO[LLM structured output<br/>Pydantic schemas]
        SO --> DF[(Editable tables<br/>pandas)]
        DF --> VIZ[Altair charts + ratios]
    end

    REACT <-->|chat| LLM{{Groq API<br/>LLM}}
    SO <-->|JSON| LLM
    UI <--> REACT
    UI <--> DF

    VIZ --> PDF[PDF report<br/>report_pdf.py]
    DF --> XL[Excel workbook<br/>excel_export.py]
    REACT -->|Q&A transcript| PDF
    REACT -->|Q&A transcript| XL
```

### Chat flow (question → answer)

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Agent as ReAct agent
    participant Tool as analyze_financial_report
    participant LLM as Groq LLM
    participant Mem as MemorySaver

    User->>UI: "How did revenue change YoY?"
    UI->>Agent: invoke(message, thread_id)
    Agent->>Mem: load earlier turns
    Agent->>LLM: question + history + tool spec
    LLM-->>Agent: call tool("revenue year over year")
    Agent->>Tool: run query
    Tool-->>Agent: top-6 matching report chunks
    Agent->>LLM: chunks as tool result
    LLM-->>Agent: answer with exact figures
    Agent->>Mem: save turn
    Agent-->>UI: markdown answer
    UI-->>User: rendered answer
```

### Chart pipeline (report → editable data → charts)

```mermaid
flowchart TB
    T[Report text] --> S1[Score chunks by topic keywords<br/>e.g. 'cash, dividend, repurchase']
    S1 --> S2[Top chunks → LLM with Pydantic schema]
    S2 --> S3[Validated object<br/>RevenueBreakdown / ProfitSummary /<br/>CashFlowSummary / BalanceSheetSummary]
    S3 --> S4[Derive missing values<br/>FCF = OCF − capex · 'Other' plug rows]
    S4 --> S5[st.data_editor<br/>user checks and corrects]
    S5 --> S6[Metrics: margins, ratios, YoY]
    S5 --> S7[Charts: bars, donut, waterfall, stacked balance sheet]
```

"Extract all charts" runs the four extractions in parallel threads. Each one fails on its own,
so one bad section never blocks the others.

### Design decisions

| Decision | Why |
|---|---|
| Keyword retrieval rather than embeddings | Earnings releases are short; keyword scoring is fast, free, and needs no vector store |
| Structured output (Pydantic) for charts | The model returns typed numbers instead of prose, so charts never depend on parsing free text |
| Editable tables between model and charts | Model extraction can be wrong; the user verifies figures before they reach charts and exports |
| Derived values computed in code, not by the LLM | Margins, ratios, FCF and plug rows are arithmetic; code is exact, models aren't |
| Excel change columns as formulas | Corrections made in Excel recalculate automatically |
| Live model list from Groq | Groq retires models; the dropdown only offers models the key can use |

### Module map

| File | Responsibility |
|---|---|
| [app.py](app.py) | Streamlit UI: setup, chat, chart sections, export buttons |
| [financial_agent.py](financial_agent.py) | PDF extraction, chunking, retrieval tool, ReAct agent; also a CLI |
| [revenue_charts.py](revenue_charts.py) | Extraction schemas, LLM extraction, derived metrics, Altair charts |
| [report_pdf.py](report_pdf.py) | Renders charts to PNG and lays out the PDF report |
| [excel_export.py](excel_export.py) | Builds the formatted Excel workbook |

## How it works

1. **PDF extraction**: PyMuPDF reads every page, tagged with its page number.
2. **Analysis tool**: `analyze_financial_report` splits the text into chunks and returns the ones most relevant to a query, so the model works from the report's own figures.
3. **Agent**: a LangGraph ReAct agent on Groq calls the tool, then answers as a financial analyst.
4. **Memory**: a `MemorySaver` checkpointer keeps the conversation, so follow-ups like "how does that compare to last year?" work.

## Example questions

- Summarize this quarter's financial performance.
- What was total revenue and how did it change year over year?
- What are the operating margin and net income?
- What guidance did the company give for next quarter?
