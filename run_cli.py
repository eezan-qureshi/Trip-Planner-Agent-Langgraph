import os
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

from graph import build_graph, initial_state, pending_interrupt

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DB = "trip_memory_cli.db"

REQUEST = "3 days in Lahore for 2 people, total budget PKR 60000. Show the budget in USD too."


def show(graph, cfg):
    snap = graph.get_state(cfg)
    info = pending_interrupt(snap)
    if info:
        print(f"\n--- PLAN (version {info['revisions']}) ---")
        print(info["itinerary"])
        print("---")
        print(info["question"])
    else:
        print("\nFINISHED with status:", snap.values.get("status"))


def main():
    if not API_KEY:
        raise SystemExit("Set GROQ_API_KEY in your .env file first.")

    graph, conn = build_graph(API_KEY, MODEL, DB)
    cfg = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:6]}"}}

    print("Mermaid drawing:\n", graph.get_graph().draw_mermaid())

    print("\n(1) First run: runs until the approval step")
    graph.invoke(initial_state(REQUEST), cfg)
    show(graph, cfg)
    print("tools_used:", graph.get_state(cfg).values["tools_used"])

    print("\n(2) Customer feedback")
    graph.invoke(Command(resume="Add one cheap restaurant to each day."), cfg)
    show(graph, cfg)

    print("\n(3) Customer says yes")
    graph.invoke(Command(resume="yes"), cfg)
    show(graph, cfg)

    # Memory check: close the connection, reopen the same file
    conn.close()
    graph2, conn2 = build_graph(API_KEY, MODEL, DB)
    saved = graph2.get_state(cfg).values
    print("\nAfter restart -> status:", saved.get("status"),
          "| plan saved:", bool(saved.get("itinerary")),
          "| revisions:", saved.get("revisions"))
    conn2.close()


if __name__ == "__main__":
    main()
