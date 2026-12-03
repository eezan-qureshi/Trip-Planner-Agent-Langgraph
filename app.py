import html
import os
import uuid

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langgraph.types import Command

from graph import (
    MAX_REVISIONS,
    build_graph,
    initial_state,
    list_threads,
    pending_interrupt,
)

load_dotenv()

st.set_page_config(page_title="Trip Planner Agent Team", page_icon="🧳", layout="wide")

DEFAULT_REQUEST = (
    "3 days in Lahore for 2 people, total budget PKR 60000. Show the budget in USD too."
)
NODE_LABELS = {
    "supervisor": "🧭 Supervisor decided the next step",
    "budget_agent": "💰 Budget agent finished (weather + currency tools)",
    "itinerary_agent": "🗺️ Itinerary agent wrote a plan",
    "approval": "🙋 Approval step",
    "book_trip": "🎫 Trip booked",
    "cancelled": "🚫 Trip cancelled",
}


# ---------------------------------------------------------------- setup (key from .env only)
api_key = os.getenv("GROQ_API_KEY", "")
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not api_key:
    st.title("🧳 Trip Planner Agent Team")
    st.error("GROQ_API_KEY not found. Create a `.env` file next to app.py "
             "(copy `.env.example`), paste your key, and restart the app.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_graph(key: str, model_name: str):
    return build_graph(key, model_name, db_path="trip_memory.db")


graph, conn = get_graph(api_key, model)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None


# ---------------------------------------------------------------- callbacks
def start_trip():
    st.session_state.thread_id = uuid.uuid4().hex[:8]
    st.session_state.pending = ("start", st.session_state.request_box)


def answer(value: str):
    st.session_state.pending = ("resume", value)


def send_feedback():
    text = st.session_state.get("feedback_box", "").strip()
    if text:
        st.session_state.pending = ("resume", text)
        st.session_state.feedback_box = ""


def new_trip():
    st.session_state.thread_id = None


def open_trip(thread_id: str):
    st.session_state.thread_id = thread_id


# ---------------------------------------------------------------- sidebar: memory (hidden by default)
with st.sidebar:
    st.button("➕ New trip", on_click=new_trip, use_container_width=True)
    st.divider()
    show_memory = st.toggle("📂 Load a trip from memory", value=False,
                            help="Your old trips are saved in trip_memory.db but stay hidden until you ask.")
    if show_memory:
        threads = list_threads(conn)
        if not threads:
            st.caption("Memory is empty.")
        for tid in threads:
            vals = graph.get_state({"configurable": {"thread_id": tid}}).values
            label = (vals.get("request") or tid)[:38]
            st.button(
                f"{label}  ·  {vals.get('status') or 'pending'}",
                key=f"open_{tid}", on_click=open_trip, args=(tid,), use_container_width=True,
            )


# ---------------------------------------------------------------- streaming run
def run_stream(payload, cfg):
    """Run the graph and show progress live (node updates + itinerary tokens)."""
    live_text, buffer = None, ""
    try:
        with st.status("The agent team is working...", expanded=True) as status:
            live_text = st.empty()
            for mode, chunk in graph.stream(
                payload, cfg, stream_mode=["updates", "messages"]
            ):
                if mode == "updates":
                    for node in chunk:
                        if node == "__interrupt__":
                            status.write("⏸️ Waiting for your approval")
                        else:
                            status.write(NODE_LABELS.get(node, node))
                elif mode == "messages":
                    piece, meta = chunk
                    if (
                        meta.get("langgraph_node") == "itinerary_agent"
                        and isinstance(piece.content, str)
                        and piece.content
                    ):
                        buffer += piece.content
                        live_text.markdown(buffer + "▌")
            live_text.empty()
            status.update(label="Done", state="complete", expanded=False)
    except Exception as e:  # noqa: BLE001
        st.error(f"Something went wrong: {e}")


def show_mermaid(code: str):
    components.html(
        f"""<pre class="mermaid">{html.escape(code)}</pre>
        <script type="module">
          import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs";
          mermaid.initialize({{ startOnLoad: true }});
        </script>""",
        height=520, scrolling=True,
    )


# ---------------------------------------------------------------- main page
st.title("🧳 Trip Planner Agent Team")
st.caption("Budget agent (tools) + itinerary agent + supervisor + your approval + saved memory")

thread_id = st.session_state.thread_id

if thread_id is None:
    st.text_area("Describe your trip", value=DEFAULT_REQUEST, key="request_box", height=100)
    st.button("🚀 Plan my trip", type="primary", on_click=start_trip)
    st.stop()

cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

pending = st.session_state.pop("pending", None)
if pending:
    kind, value = pending
    payload = initial_state(value) if kind == "start" else Command(resume=value)
    run_stream(payload, cfg)

snapshot = graph.get_state(cfg)
values = snapshot.values or {}
interrupt_info = pending_interrupt(snapshot)
status_value = values.get("status", "")

st.markdown(f"**Request:** {values.get('request', '')}")
st.caption(f"Trip id: `{thread_id}`")

m1, m2, m3 = st.columns(3)
m1.metric("Plan version", values.get("revisions", 0))
m2.metric("Tools used", len(set(values.get("tools_used", []))))
m3.metric("Status", status_value or ("waiting for you" if interrupt_info else "-"))

left, right = st.columns([3, 2])

with left:
    st.subheader("🗺️ Itinerary")
    if values.get("itinerary"):
        st.markdown(values["itinerary"])
    else:
        st.write("No plan yet.")

with right:
    st.subheader("💰 Budget & weather")
    budget = next(
        (r for r in reversed(values.get("results", [])) if r.startswith("budget:")), None
    )
    st.markdown(budget[len("budget:"):].strip() if budget else "No budget yet.")
    used = sorted(set(values.get("tools_used", [])))
    if used:
        st.caption("Tools called: " + ", ".join(f"`{t}`" for t in used))

st.divider()

if interrupt_info:
    st.subheader("🙋 Your decision")
    st.write(interrupt_info["question"])
    c1, c2 = st.columns(2)
    c1.button("✅ Approve & book", on_click=answer, args=("yes",),
              type="primary", use_container_width=True)
    c2.button("❌ Cancel trip", on_click=answer, args=("no",), use_container_width=True)
    if values.get("revisions", 0) < MAX_REVISIONS:
        st.text_input("Or write feedback for a rewrite",
                      placeholder="e.g. Add one cheap restaurant to each day.",
                      key="feedback_box")
        st.button("🔁 Send feedback", on_click=send_feedback)
    else:
        st.caption("Maximum number of rewrites reached: approve or cancel.")
elif status_value == "booked":
    st.success("Trip booked! (pretend booking, nothing was really purchased)")
elif status_value == "cancelled":
    st.warning("Trip cancelled. Nothing was booked.")

with st.expander("🔎 Agent trace (results log)"):
    for line in values.get("results", []):
        st.text(line[:300])

with st.expander("📈 Graph diagram"):
    mermaid_code = graph.get_graph().draw_mermaid()
    show_mermaid(mermaid_code)
    st.code(mermaid_code, language="text")