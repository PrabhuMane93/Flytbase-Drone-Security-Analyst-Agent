"""Ask the real agent about one simulated scenario, and save the conversation.

It uses a temporary database that only contains that scenario. Any suggested
action is rejected. Run: uv run python evals/agent_check.py [scenario]
"""

import sys
import tempfile
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from drone_analyst.agent import Analyst, make_chat_model, write_summary
from drone_analyst.config import ROOT, load_rules, load_site
from drone_analyst.pipeline import Pipeline
from drone_analyst.reporting import summary_facts
from drone_analyst.scenario import load_scenario, scenario_frames
from drone_analyst.storage import Store
from drone_analyst.vlm import load_settings

QUESTIONS = [
    "What objects were in the video?",
    "Which was seen first, and where?",
    "What action do you recommend, if any, and why?",
]


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "repeat_visits_confirmed"
    site, settings = load_site(), load_settings()
    scenario = load_scenario(ROOT / "scenarios" / f"{name}.yaml")
    lines = [f"# Live agent check: {name}", "", f"Model: `{settings.model}`. Simulated data only.",
             "Waiting or model loading can affect the times."]  # fmt: skip

    def log(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / "security.db"
        store = Store(db)
        pipeline = Pipeline(site, load_rules(site), store, scenario.id)
        for frame, analysis in scenario_frames(scenario, site):
            pipeline.process(frame, analysis)
        facts = summary_facts(store, site, scenario.id)

        llm = make_chat_model(settings)
        analyst = Analyst(llm, site, db, scenario.id, Path(folder) / "agent.db")
        for question in QUESTIONS:
            started = time.monotonic()
            result = analyst.ask(question, "check")
            seconds = time.monotonic() - started
            values = analyst.graph.get_state(analyst._config("check")).values
            messages = values["messages"]
            start = max(
                i for i, m in enumerate(messages)
                if isinstance(m, HumanMessage) and not m.additional_kwargs.get("reminder")
            )  # fmt: skip
            calls = [
                f"{call['name']}({call['args']})" if call["name"] != "submit_answer"
                else "submit_answer"
                for m in messages[start:] if isinstance(m, AIMessage) for call in m.tool_calls
            ]  # fmt: skip
            log(f"\n## {question}")
            log(f"- Time: {seconds:.1f} s, model calls: {values['model_calls']}, "
                f"rejected drafts: {values['rejected_drafts']}, plain-text replies: "
                f"{values['reminders']}, error: {values['error']}")  # fmt: skip
            log(f"- Tools: {', '.join(calls) or 'none'}")
            log(f"- Source check passed: {result.verified}. Frames: {result.frame_ids}")
            log(f"- Answer: {result.answer}")
            draft = values["draft"] or {}
            log(f"- Action sent: {draft.get('action')}, place: {draft.get('action_zone')!r}, "
                f"place retry: {values['place_retried']}")  # fmt: skip
            if result.proposal:
                proposal = result.proposal
                log(f"- Suggested action: {proposal['type']} in {proposal['zone']}. "
                    f"Reason: {proposal['reason']}")  # fmt: skip
                log(f"- Saved actions before the decision: {len(store.actions(scenario.id))}")
                after = analyst.decide(False, "check")
                decisions = [a["decision"] for a in store.actions(scenario.id)]
                log(f"- Test rejected it: {after.note} Saved decisions: {decisions}")
            elif result.note:
                log(f"- Note: {result.note}")
        analyst.close()

        started = time.monotonic()
        text, by_model = write_summary(llm, facts)
        log("\n## Video summary")
        log(f"- Time: {time.monotonic() - started:.1f} s. Written by Qwen: {by_model}")
        log(f"- {text}")
        store.close()

    out = ROOT / "evals" / "results" / f"agent_{name}.md"
    out.write_text("\n".join(lines) + "\n")


main()
