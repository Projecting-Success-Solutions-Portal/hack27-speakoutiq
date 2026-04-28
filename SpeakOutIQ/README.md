# NDA Impact Engine

Streamlit dashboard for exploring survey data on workplace NDAs, harm, reporting, and sector patterns, with optional local LLM–assisted policy briefs (Ollama).

## Requirements

- **Python** 3.10 or newer (3.11+ recommended)
- A web browser

## First-time setup

From the project folder (`Hackathon2`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

## Start the app

With the virtual environment activated:

```bash
streamlit run nda_impact_engine.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser.

To use a specific port:

```bash
streamlit run nda_impact_engine.py --server.port 8501
```

Stop the server with **Ctrl+C** in the terminal.

## Optional: AI policy briefs (Ollama)

Critical/High insight cards can call a local model for wording. Install and run [Ollama](https://ollama.com), pull a chat model (for example `llama3`), then start it before or while you use the app:

```bash
ollama pull llama3
ollama serve
```

If Ollama runs on another machine or port, set:

```bash
export OLLAMA_HOST="http://127.0.0.1:11434"
```

Optional: `OLLAMA_MODEL` (defaults to `llama3`). To relax post-checks on model output (not recommended for production), set `LLM_STRICT_GROUNDING=0`.

## Data

Upload an **Excel** (`.xlsx` or `.xls`) survey export through the app. The file should include the columns your pipeline expects (see `nda_impact_engine.py` and `build_derived_fields`).

## Project layout (main files)

| File | Role |
|------|------|
| `nda_impact_engine.py` | Streamlit entry point |
| `prioritisation_engine.py` | Scored prioritised insights |
| `insight_engine.py` | Additional statistical insight cards |
| `interactive_dashboard.py` | Interactive charts and pivot-style views |
| `llm.py` | Ollama integration and policy-brief prompts |
