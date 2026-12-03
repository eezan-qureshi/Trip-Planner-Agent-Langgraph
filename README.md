# 🧳 Trip Planner Agent Team (LangGraph + Streamlit)

Capstone project built from the two LangGraph lectures (Lecture 1 + Part 2 Lab).

A customer asks for a trip. A team of agents plans it, **you approve it**, and everything is saved in SQLite.

```
START → supervisor ──budget────► budget_agent (tools: weather + currency) ─┐
              │   └─itinerary──► itinerary_agent (writer) ────────────────┤ back to supervisor
              └─FINISH──► approval ──yes──► book_trip → END
                            │ │
                            │ └──no───► cancelled → END
                            └─ feedback ─► itinerary_agent (rewrite, max 3)
```

## What from the lectures is used where
| Idea | File / place |
|---|---|
| State + reducers (`operator.add`) | `graph.py` → `TripState` |
| Tools + ReAct agent (`create_agent`) | `tools.py`, `budget_agent` |
| Supervisor with checked answer + step limit | `graph.py` → `supervisor` |
| Human in the loop (`interrupt`, `Command(resume=...)`) | `graph.py` → `approval` |
| `Command(goto=..., update=...)` | `supervisor`, `approval` |
| Streaming (`updates` + `messages`) | `app.py` → `run_stream` |
| SQLite memory (`SqliteSaver`) | `build_graph`, saved trips in the sidebar |
| Mermaid drawing | "Graph diagram" expander in the app |

## Run it in VS Code (Windows)
1. Install Python 3.10+ and open this folder in VS Code (`File → Open Folder`).
2. Open the terminal (`Ctrl + ~`) and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   (Mac/Linux: `source .venv/bin/activate`)
3. In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `.venv` one.
4. Install packages:
   ```
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env` and paste your Groq API key
   (or just type the key in the app's sidebar).
6. Start the app:
   ```
   streamlit run app.py
   ```
   The browser opens at http://localhost:8501.

Optional terminal test (no Streamlit): `python run_cli.py`.
You can also use the Run and Debug panel (F5): `.vscode/launch.json` is included.

## How to use the app
1. Write the trip request (a test request is already filled in) and press **Plan my trip**.
2. Watch the team work live. The graph **stops** at approval.
3. Choose: **Approve**, **Cancel**, or write **feedback** (e.g. "Add one cheap restaurant to each day") to get a new version.
4. Nothing is "booked" before you approve. Old trips stay in the sidebar (file `trip_memory.db`), even after restarting the app.

## Notes
- Weather and currency rates are fake demo data (`tools.py`).
- If you get `model not found` or `tool_use_failed`, change the model in the sidebar, for example to `llama-3.3-70b-versatile`.
- The supervisor asks the LLM for the next step, then Python **checks** the answer (see `supervisor`). Since the order is fixed here, a wrong answer is simply corrected.
