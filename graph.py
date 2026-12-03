"""The Trip Planner agent team, built with LangGraph.

    START -> supervisor --budget----> budget_agent ----+
                 |   \\--itinerary--> itinerary_agent ---+--> back to supervisor
                 \\--FINISH--> approval --yes--> book_trip -> END
                                  |  \\--no---> cancelled -> END
                                  \\-- feedback --> itinerary_agent (rewrite)

Ideas used from the lectures: state + reducers, tools + ReAct agent,
supervisor pattern with a checked answer and a step limit,
interrupt / Command(resume=...) for human approval, SQLite memory.
"""
import operator
import re
import sqlite3
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from tools import TOOLS

MAX_SUPERVISOR_STEPS = 4   # safety limit for the supervisor loop
MAX_REVISIONS = 3          # the customer can ask for at most 3 drafts


# ---------------------------------------------------------------- Lab step 2: state
class TripState(TypedDict):
    request: str
    results: Annotated[list, operator.add]       # every worker adds a line here
    steps: int
    tools_used: Annotated[list, operator.add]    # names of tools the agent called
    itinerary: str
    feedback: str
    revisions: int
    status: str


def initial_state(request: str) -> dict:
    return {
        "request": request,
        "results": [],
        "steps": 0,
        "tools_used": [],
        "itinerary": "",
        "feedback": "",
        "revisions": 0,
        "status": "",
    }


# ---------------------------------------------------------------- prompts
SUPERVISOR_PROMPT = """You are the supervisor of a trip-planning team with two workers.
budget: checks the weather and converts currency with tools, then splits the budget.
itinerary: writes the day-by-day plan (needs the budget result first).
Look at the request and the results so far.
Order: budget first, then itinerary, then FINISH.
Reply with ONE word only: budget, itinerary or FINISH."""

BUDGET_PROMPT = """You are a trip budget assistant.
- Use get_weather for the destination city.
- Use convert_currency (from PKR) whenever the request asks for another currency.
- Never guess numbers: weather and conversions must come from the tools.
- Give a SHORT cost table in PKR (accommodation, food, transport, activities,
  buffer) that adds up to the total budget, then the converted total, then one
  line about the weather."""


def _text(content) -> str:
    """Message content is normally a string; be safe if a model returns a list."""
    return content if isinstance(content, str) else str(content)


def build_graph(api_key: str, model: str, db_path: str = "trip_memory.db"):
    """Build and compile the graph. Returns (graph, sqlite_connection)."""
    llm = ChatGroq(model=model, temperature=0.3, api_key=api_key)    # creative: writing
    llm0 = ChatGroq(model=model, temperature=0, api_key=api_key)     # strict: routing/tools

    # ------------------------------------------------ Lab step 3: budget agent (ReAct)
    budget_runner = create_agent(llm0, TOOLS, system_prompt=BUDGET_PROMPT)

    def budget_agent(state: TripState):
        last_error = None
        for _ in range(2):   # small models sometimes write a broken tool call: retry once
            try:
                out = budget_runner.invoke(
                    {"messages": [{"role": "user", "content": state["request"]}]}
                )
                text = _text(out["messages"][-1].content)
                used = [m.name for m in out["messages"] if m.type == "tool"]
                return {"results": [f"budget: {text}"], "tools_used": used}
            except Exception as e:  # noqa: BLE001
                last_error = e
        return {"results": [f"budget: error - {last_error}"], "tools_used": []}

    # ------------------------------------------------ Lab step 4: itinerary agent
    def itinerary_agent(state: TripState):
        budget_text = next(
            (r for r in reversed(state["results"]) if r.startswith("budget:")),
            "budget: (not available)",
        )
        human = f"Trip request: {state['request']}\n\nBudget and weather info:\n{budget_text}"
        if state["feedback"]:
            human += (
                f"\n\nPrevious plan:\n{state['itinerary']}"
                f"\n\nFeedback from the customer: {state['feedback']}"
                "\nPlease rewrite the plan and apply the feedback."
            )
        msg = llm.invoke([
            SystemMessage(
                "You are a trip planner. Write a short day-by-day plan (Day 1, Day 2, ...) "
                "with 3 bullet points per day. It must fit the budget and mention the "
                "weather. Write only the plan."
            ),
            HumanMessage(human),
        ])
        return {
            "itinerary": _text(msg.content),
            "results": ["itinerary: done"],
            "revisions": state["revisions"] + 1,
        }

    # ------------------------------------------------ Lab step 5: supervisor
    def supervisor(
        state: TripState,
    ) -> Command[Literal["budget_agent", "itinerary_agent", "approval"]]:
        steps = state["steps"] + 1
        done = {r.split(":")[0] for r in state["results"]}
        missing = [w for w in ("budget", "itinerary") if w not in done]
        expected = missing[0] if missing else "finish"

        msg = llm0.invoke([
            SystemMessage(SUPERVISOR_PROMPT),
            HumanMessage(f"Request: {state['request']}\nResults so far: {state['results']}"),
        ])
        word = re.sub(r"[^a-z]", "", _text(msg.content).lower())

        # SAFETY 1: the LLM's word is checked. Anything unexpected (unknown word,
        # FINISH too early, wrong order) is replaced by the correct next step.
        if word != expected:
            word = expected
        # SAFETY 2: step limit
        if steps > MAX_SUPERVISOR_STEPS:
            word = "finish"

        goto = {"budget": "budget_agent", "itinerary": "itinerary_agent", "finish": "approval"}[word]
        return Command(goto=goto, update={"steps": steps})

    # ------------------------------------------------ Lab step 6: approval + booking
    def approval(
        state: TripState,
    ) -> Command[Literal["book_trip", "itinerary_agent", "cancelled"]]:
        # The graph STOPS here. Code before interrupt() runs again on resume,
        # so there must be no side effects (no booking) before this line.
        answer = str(interrupt({
            "question": "Approve this trip? Reply yes / no, or write feedback for a rewrite.",
            "itinerary": state["itinerary"],
            "revisions": state["revisions"],
        }))
        a = answer.strip().lower()
        if a == "yes":
            return Command(goto="book_trip")
        if a == "no" or state["revisions"] >= MAX_REVISIONS:
            return Command(goto="cancelled")
        # anything else = feedback -> rewrite (reset the supervisor step counter)
        return Command(
            goto="itinerary_agent",
            update={"feedback": answer.strip(), "steps": 0},
        )

    def book_trip(state: TripState):
        print("(pretend) trip booked!")   # the ONLY place where booking happens
        return {"status": "booked"}

    def cancelled(state: TripState):
        return {"status": "cancelled"}

    # ------------------------------------------------ Lab step 7: build + SQLite memory
    b = StateGraph(TripState)
    b.add_node("supervisor", supervisor)
    b.add_node("budget_agent", budget_agent)
    b.add_node("itinerary_agent", itinerary_agent)
    b.add_node("approval", approval)
    b.add_node("book_trip", book_trip)
    b.add_node("cancelled", cancelled)

    b.add_edge(START, "supervisor")
    b.add_edge("budget_agent", "supervisor")       # workers report back to the boss
    b.add_edge("itinerary_agent", "supervisor")
    b.add_edge("book_trip", END)
    b.add_edge("cancelled", END)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    graph = b.compile(checkpointer=SqliteSaver(conn))
    return graph, conn


# ---------------------------------------------------------------- helpers for the UIs
def pending_interrupt(snapshot):
    """Return what the paused graph passed to interrupt(...), or None."""
    for task in snapshot.tasks:
        for itr in task.interrupts:
            return itr.value
    return None


def list_threads(conn, limit: int = 10) -> list[str]:
    """Saved trips (thread ids), newest first."""
    try:
        rows = conn.execute(
            "SELECT thread_id, MAX(checkpoint_id) AS m FROM checkpoints "
            "GROUP BY thread_id ORDER BY m DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [r[0] for r in rows]
    except sqlite3.Error:
        return []
