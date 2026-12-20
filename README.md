# Reflexion Research Agent

![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.5%2B-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2%2B-1C3C3C)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-gemini--3.5--flash--lite-4285F4?logo=googlegemini&logoColor=white)
![Tavily](https://img.shields.io/badge/Search-Tavily-000000)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

A self-correcting AI research assistant built with **LangGraph**, **LangChain**, **Google Gemini**, **Tavily Search**, and **Streamlit**. Inspired by the Reflexion pattern, the agent generates an initial ~250-word draft, critiques its own response for missing and superfluous content, formulates targeted web search queries, retrieves external evidence via Tavily, and iteratively revises its answer with numbered citations.

---

## Problem Statement & Objectives

Single-pass LLM responses to open-ended research questions often suffer from outdated information, unsupported claims, or unexamined gaps.

The objectives of this project are to:
- **Enforce structured self-critique** using Pydantic schemas so every response explicitly identifies what is missing and what is superfluous.
- **Ground revisions in live web search** by converting the agent's self-generated search queries into batched Tavily API calls.
- **Produce verifiable outputs** with inline numerical citations and a dedicated `References` list.
- **Support multi-turn conversational sessions** with LangGraph checkpointing and an interactive Streamlit interface that exposes intermediate reasoning steps.

---

## Key Implemented Features

- **Dual-Mode LangGraph Orchestration (`main.py`):** Cyclic `StateGraph` using `AgentState` (`MessagesState` + `mode: Literal["revise", "straight"]`) with a `route_mode` conditional entrypoint from `START`:
  - **Straight Answer (`straight`):** Generates a direct ~250-word response via `straight_responder` and exits immediately to `END` without web search or revision.
  - **Reflexion Loop (`draft` → `execute_tools` → `revise`):** Iteratively critiques and revises answers using Tavily search results, bounded by `event_loop` (`MAX_ITERATIONS = 2`).
- **Structured Tool-Calling Outputs (`schemas.py`):** Enforces `StraightAnswer` (direct answer), `AnswerQuestion` (drafting + reflection + search queries), and `ReviseAnswer` (revised answer + reflection + search queries + references) via `llm.bind_tools(..., tool_choice=...)`.
- **Batched Web Search (`tool_executor.py`):** Wraps `TavilySearch(max_results=3, search_depth="basic")` in a `ToolNode` (`execute_tools`) that runs `tavily_tool.batch(...)` across all generated `search_queries`.
- **In-Memory Session Checkpointing (`main.py`):** Uses `MemorySaver` keyed by `thread_id` so multi-turn conversations retain message history per session.
- **Interactive Streamlit UI (`app.py`):**
  - Provides a bottom `st.segmented_control` toggle to switch between **⚡ Straight Answer** (default) and **🔍 Revise (Reflexion)** modes.
  - Streams node updates in real time (`stream_mode="updates"`) via `render_step`, persisting execution steps and status labels (`"Search complete!"` / `"Research complete!"`) across chat history.
  - Displays collapsible **Initial Draft** and **Revised Draft** panels containing the agent's `missing` critique, `superfluous` critique, and generated `search_queries`.
  - Shows Tavily web search completion status (`🌐 Web Search Completed (Tavily)`) or straight answer generation (`⚡ Straight Answer Generated`) and renders the final answer alongside a numbered **References** section.
  - Provides a **New Chat** sidebar button that rotates the session `thread_id`.
- **CLI Runner & Graph Export (`main.py`):** Includes a `__main__` entrypoint that exports the compiled graph diagram to `graph.png` via `draw_mermaid_png` and invokes the graph from the terminal.

---

## Architecture Overview

The application separates responsibilities across five Python modules:

1. **Schemas (`schemas.py`):** Defines `Reflection`, `AnswerQuestion`, `ReviseAnswer`, and `StraightAnswer` Pydantic models.
2. **Chains (`chains.py`):** Configures `ChatGoogleGenerativeAI` (`llm` as `gemini-3.5-flash-lite` with `thinking_level="minimal"`, `timeout=30`; plus `straight_llm` defined as `gemini-3.8-flash`, `timeout=30`) and builds three LCEL runnables: `first_responder` (`AnswerQuestion`), `revisor` (`ReviseAnswer`), and `straight_responder` (`StraightAnswer`, bound to `llm`).
3. **Tool Execution (`tool_executor.py`):** Registers `run_queries` as two `StructuredTool`s named `AnswerQuestion` and `ReviseAnswer` inside a LangGraph `ToolNode`, allowing the graph to execute tool calls emitted by either `draft` or `revise`.
4. **Graph Orchestration (`main.py`):** Uses `AgentState` (`MessagesState` + `mode`) and routes from `START` via `route_mode` to either `straight -> END` or `draft -> execute_tools -> revise`, where `event_loop` evaluates `count_tool_visits > MAX_ITERATIONS` (`2`) to either loop back to `execute_tools` or terminate at `END`.
5. **Frontend (`app.py`):** Imports the compiled `graph` from `main.py`, exposes a `st.segmented_control` mode selector, and streams state updates via `render_step` into a Streamlit chat interface.

---

## Architecture Diagram

```mermaid
flowchart TD
    U["User Prompt + Mode (Streamlit UI / CLI)"] --> S(["START"])
    S --> M{"route_mode: mode == 'straight'?"}
    M -- "Yes" --> ST["straight (straight_responder | StraightAnswer)"]
    ST --> F(["END"])
    M -- "No (revise)" --> D["draft (first_responder | AnswerQuestion)"]
    D --> T["execute_tools (ToolNode -> TavilySearch.batch)"]
    T --> R["revise (revisor | ReviseAnswer)"]
    R --> E{"event_loop: count_tool_visits > MAX_ITERATIONS (2)?"}
    E -- "No (count <= 2)" --> T
    E -- "Yes (count > 2)" --> F(["END"])
    F --> O["Render Final Answer + Numbered References"]
```

---

## Technology Stack

| Layer | Technology | Package / Version Constraint |
| :--- | :--- | :--- |
| Language | Python | `>=3.12` (`.python-version`: `3.12`) |
| Orchestration | LangGraph | `langgraph>=1.2.24` |
| LLM Framework | LangChain | `langchain>=1.5.2` |
| LLM Provider | Google Gemini | `langchain-google-genai>=4.5.3` (`gemini-3.5-flash-lite`) |
| Web Search | Tavily | `langchain-tavily>=0.2.18` |
| Data Validation | Pydantic v2 | `pydantic==2.14.4` (locked in `requirements.txt`) |
| Web Interface | Streamlit | `streamlit>=1.68.0` |
| Env Management | python-dotenv | `python-dotenv>=1.2.4` |
| Formatting | Black & isort | `black>=26.10.1`, `isort>=9.0.2` |

---

## Project Directory Structure

```text
reflexion-agent/
├── .devcontainer/
│   └── devcontainer.json   # Dev Container config (port 8501, Streamlit auto-start)
├── .gitignore
├── .python-version         # Pins Python 3.12
├── app.py                  # Streamlit chat UI, mode toggle & step renderer
├── chains.py               # Gemini LLM setup, prompt templates & LCEL responders
├── graph.png               # Compiled LangGraph Mermaid diagram generated by main.py
├── main.py                 # LangGraph StateGraph, route_mode, event_loop & CLI entrypoint
├── pyproject.toml          # Project metadata and dependencies
├── README.md               # Project documentation
├── requirements.txt        # Pinned dependencies exported via uv
├── schemas.py              # Pydantic models: Reflection, AnswerQuestion, ReviseAnswer, StraightAnswer
├── tool_executor.py        # TavilySearch setup & LangGraph ToolNode
└── uv.lock                 # uv lockfile
```

---

## Installation and Setup

### Prerequisites
- **Python 3.12+** (per `pyproject.toml` and `.python-version`)
- A **Google Gemini API key**
- A **Tavily API key**

### Option 1: Using `uv` (Recommended)

```bash
git clone https://github.com/bishnu-dutta/reflexion-agent.git
cd reflexion-agent
uv sync
```

### Option 2: Using `pip` and `venv`

```bash
git clone https://github.com/bishnu-dutta/reflexion-agent.git
cd reflexion-agent
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

> **Dev Container Note:** `.devcontainer/devcontainer.json` currently specifies `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`, whereas `pyproject.toml` requires Python `>=3.12`. Use a local Python 3.12+ environment if you encounter version resolution issues inside the container.

---

## Environment Variable Configuration

Both `chains.py` and `tool_executor.py` call `dotenv.load_dotenv()` at import time. Create a `.env` file in the project root with your API keys:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
```

---

## Execution Instructions

### Run the Streamlit Web App

```bash
streamlit run app.py
```

Or with `uv`:

```bash
uv run streamlit run app.py
```

### Run via CLI (`main.py`)

```bash
python main.py
```

Or with `uv`:

```bash
uv run python main.py
```

---

## Agent Workflow

1. **Mode Routing (`route_mode`):**
   - Inspects `state.get("mode")` at `START`.
   - If `mode == "straight"`, routes to `straight_node` (`straight_responder` with `StraightAnswer`) and immediately terminates at `END`.
   - Otherwise (default `"revise"` mode), routes to `draft_node` to begin the Reflexion loop.
2. **Initial Draft (`draft_node`):**
   - Receives `state["messages"]` and invokes `first_responder`.
   - Forces a tool call to `AnswerQuestion`, producing an initial ~250-word `answer`, a `reflection` (`missing` and `superfluous` critiques), and 1–2 `search_queries`.
3. **Web Search (`execute_tools`):**
   - LangGraph's `ToolNode` intercepts the `AnswerQuestion` (or `ReviseAnswer`) tool call and invokes `run_queries(search_queries, **kwargs)`.
   - `tavily_tool.batch(...)` executes each query (`max_results=3`, `search_depth="basic"`) and appends a `ToolMessage` to `state["messages"]`.
4. **Revision (`revise_node`):**
   - Invokes `revisor` with the full conversation and search results.
   - Forces a tool call to `ReviseAnswer`, updating `answer` (targeting <= 250 words), adding numerical citations, populating `references`, and generating a new `reflection` and `search_queries`.
5. **Loop Control (`event_loop`):**
   - Counts `ToolMessage` entries in `state["messages"]` since the most recent `HumanMessage`.
   - With `MAX_ITERATIONS = 2`:
     - After the **1st** `execute_tools` + `revise` pass, `count_tool_visits` is `1` (`1 > 2` is `False`), so the graph routes back to `execute_tools`.
     - After the **2nd** `execute_tools` + `revise` pass, `count_tool_visits` is `2` (`2 > 2` is `False`), so the graph routes back to `execute_tools` once more.
     - After the **3rd** `execute_tools` + `revise` pass, `count_tool_visits` is `3` (`3 > 2` is `True`), so the graph transitions to `END`.
   - Each `"revise"` turn therefore executes **1 `draft`**, **3 `execute_tools`**, and **3 `revise`** steps.

---

## Example Input & Output Structure

### Example Input (`main.py` CLI)

```text
Write about AI-Powered SOC/autonomous soc problem domain, list startups that do that and raised capital
```

### Structured Output Schema

At each `straight`, `draft`, and `revise` step, the model returns an `AIMessage` containing a tool call whose `args` dictionary matches the Pydantic schema:

- **`straight` (`StraightAnswer`):**
  - `answer`: direct ~250-word response without reflection, search queries, or references
- **`draft` (`AnswerQuestion`):**
  - `answer`: ~250-word initial response
  - `reflection.missing`: critique of omitted information
  - `reflection.superfluous`: critique of unnecessary details
  - `search_queries`: 1–2 concise Tavily search queries
- **`revise` (`ReviseAnswer`):**
  - `answer`: revised response (<= 250 words) with numerical citations (e.g., `[1]`, `[2]`)
  - `reflection`: updated `missing` and `superfluous` critiques
  - `search_queries`: follow-up queries
  - `references`: list of source URLs rendered in the Streamlit UI as `[1] ...`, `[2] ...`

---

## Future Improvements

- **Automated Test Suite:** Add unit tests for `event_loop` iteration counting, `run_queries` batching, and Pydantic schema validation.
- **Configurable Iteration Budget & Model Settings:** Expose `MAX_ITERATIONS`, `model`, `thinking_level`, and `TavilySearch` parameters via environment variables or Streamlit sidebar controls.
- **Persistent Checkpointing:** Replace `MemorySaver` with a durable LangGraph checkpointer (e.g., SQLite or Postgres) for persistence across server restarts.
- **Dev Container Alignment:** Update `.devcontainer/devcontainer.json` from Python 3.11 to Python 3.12 to match `pyproject.toml`.
- **Clean Up Unused Parsers:** Remove unused `JsonOutputToolsParser` and `PydanticToolsParser` imports/instances in `chains.py`, and move `black` and `isort` to a dev dependency group in `pyproject.toml`.

---

## License

No `LICENSE` file or license metadata in `pyproject.toml` is currently established in this repository.
