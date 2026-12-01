"""Agent tests. They use a fake model with scripted replies."""

import sqlite3
from itertools import count

import openai
import pytest
from conftest import Runner
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from drone_analyst.agent import MAX_MODEL_CALLS, Analyst, recent_messages, write_summary
from drone_analyst.reporting import coverage_periods, summary_facts
from drone_analyst.storage import Store

ids = count()


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call{next(ids)}"}])


def answer(frame_ids=(), text="One alert.", **extra):
    return call("submit_answer", answer=text, frame_ids=list(frame_ids), **extra)


class FakeModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def db(tmp_path, site, rules):
    path = tmp_path / "security.db"
    store = Store(path)
    run = Runner(site, rules, store)
    run.send(0, "Grey car parked at car park (west)")
    run.send(1, "Person in white top lying on the ground at car park (west)", "west")
    run.send(2, "??? signal lost", "west")
    store.close()
    return path


@pytest.fixture
def make(db, site, tmp_path):
    made = []

    def build(*replies):
        analyst = Analyst(FakeModel(*replies), site, db, "test", tmp_path / "agent.db")
        made.append(analyst)
        return analyst

    yield build
    for analyst in made:
        analyst.close()


def saved_actions(db):
    store = Store(db)
    try:
        return store.actions("test")
    finally:
        store.close()


ACTION = {"action": "notify_guard", "action_zone": "car_park_west", "action_reason": "Check"}


def test_answer_with_checked_frames(make):
    result = make(call("get_alerts"), answer(["f1"])).ask("Any alerts?", "t")
    assert result.verified
    assert result.frame_ids == ["f1"]


def test_invented_frame_gets_one_retry(make):
    analyst = make(call("get_alerts"), answer(["f999"]), answer(["f1"]))
    assert analyst.ask("Any alerts?", "t").frame_ids == ["f1"]


def test_two_invented_frames_give_no_conclusion(make):
    result = make(call("get_alerts"), answer(["f999"]), answer(["f998"])).ask("Alerts?", "t")
    assert not result.verified
    assert "No conclusion" in result.answer
    assert result.frame_ids == ["f1"]  # records only


def test_invented_frame_in_the_text_is_rejected(make):
    bad = answer(["f1"], text="See test-00099.")
    result = make(call("get_alerts"), bad, bad.model_copy(update={"id": None})).ask("?", "t")
    assert not result.verified


def test_must_use_tools_before_answering(make):
    result = make(answer(), call("get_alerts"), answer(["f1"])).ask("Any alerts?", "t")
    assert result.verified


def test_plain_text_is_not_accepted_as_an_answer(make):
    result = make(AIMessage("All clear!"), AIMessage("All clear!")).ask("Anything?", "t")
    assert not result.verified
    assert "All clear" not in result.answer


def test_reminder_keeps_this_turns_evidence(make):
    analyst = make(call("get_alerts"), AIMessage("Not sure."), answer(["f1"]))
    assert analyst.ask("Any alerts?", "t").verified
    messages = analyst.llm.seen[2]
    assert [m.type for m in messages] == ["system", "human", "ai", "tool", "ai", "human"]
    assert messages[1].content == "Any alerts?"


def test_frames_from_an_earlier_turn_cannot_be_cited(make):
    analyst = make(
        call("get_alerts"), answer(["f1"]),
        call("get_coverage", zone="car_park_west"), answer(["f1"]), answer(["f1"]),
    )  # fmt: skip
    assert analyst.ask("Any alerts?", "t").verified
    assert not analyst.ask("And now?", "t").verified


def test_follow_up_remembers_the_chat_but_not_old_tool_results(make):
    analyst = make(call("get_alerts"), answer(["f1"]), call("get_alerts"), answer(["f1"]))
    analyst.ask("Any alerts?", "t")
    analyst.ask("Where?", "t")
    messages = analyst.llm.seen[2]
    assert [m.content for m in messages[1:]] == ["Any alerts?", "One alert.", "Where?"]


def test_no_results_can_still_be_answered(make):
    analyst = make(call("search_events", kind="truck"), answer(text="No trucks were recorded."))
    result = analyst.ask("Any trucks?", "t")
    assert result.verified
    assert result.frame_ids == []


def test_bad_tool_input_is_returned_to_the_model(make):
    analyst = make(call("get_coverage", zone="moon"), call("get_alerts"), answer(["f1"]))
    assert analyst.ask("Coverage?", "t").verified
    assert "unknown zone" in analyst.llm.seen[1][-1].content


def test_agent_stops_after_the_model_call_limit(make):
    analyst = make(*[call("get_alerts") for _ in range(MAX_MODEL_CALLS + 3)])
    assert not analyst.ask("Loop?", "t").verified
    assert len(analyst.llm.seen) == MAX_MODEL_CALLS


def test_model_failure_does_not_break_the_chat(make):
    analyst = make(openai.OpenAIError("down"), call("get_alerts"), answer(["f1"]))
    assert "isn't available" in analyst.ask("Any alerts?", "t").answer
    assert analyst.ask("Try again", "t").verified


def test_action_waits_for_approval_and_runs_once(make, db):
    analyst = make(call("get_alerts"), answer(["f1"], **ACTION))
    result = analyst.ask("What should we do?", "t")
    assert result.proposal["type"] == "notify_guard"
    assert saved_actions(db) == []
    with pytest.raises(ValueError, match="first"):
        analyst.ask("Another question", "t")

    assert "approved and recorded" in analyst.decide(True, "t").note
    with pytest.raises(ValueError, match="no action"):
        analyst.decide(True, "t")
    [action] = saved_actions(db)
    assert action["decision"] == "approved"


def test_recording_the_same_action_twice_saves_it_once(make, db):
    analyst = make()
    proposal = {"id": "a1", "type": "notify_guard", "zone": "car_park_west", "reason": ""}
    for _ in range(2):
        analyst._record({"proposal": proposal, "decision": "approved"})
    assert len(saved_actions(db)) == 1


def test_rejected_action_does_not_run(make, db):
    analyst = make(call("get_alerts"), answer(["f1"], **ACTION))
    analyst.ask("What should we do?", "t")
    assert "nothing ran" in analyst.decide(False, "t").note
    assert [a["decision"] for a in saved_actions(db)] == ["rejected"]


def test_approval_survives_a_restart(make, db):
    make(call("get_alerts"), answer(["f1"], **ACTION)).ask("What should we do?", "t")
    restarted = make()
    assert restarted.pending("t")
    restarted.decide(True, "t")
    assert len(saved_actions(db)) == 1


def test_action_in_an_unknown_place_is_ignored_after_one_retry(make, db):
    bad = ACTION | {"action_zone": "moon"}
    analyst = make(call("get_alerts"), answer(["f1"], **bad), answer(["f1"], **bad))
    result = analyst.ask("What now?", "t")
    assert result.verified  # the answer is kept
    assert result.proposal is None
    assert "ignored" in result.note
    assert saved_actions(db) == []


def test_every_read_tool_works(make):
    analyst = make()
    inputs = {
        "search_events": {"kind": "car", "start": "2026-12-01T13:00:00"},
        "get_frames": {"frame_ids": ["f0", "missing"]},
        "get_alerts": {},
        "get_visits": {"place": "whole_site"},
        "get_coverage": {"zone": "car_park_west"},
        "get_summary": {},
        "list_objects": {},
        "get_timeline": {},
    }
    assert set(inputs) == set(analyst.tools)
    results = {name: analyst.tools[name].invoke(args) for name, args in inputs.items()}
    assert results["search_events"]["frame_ids"] == ["f0"]
    assert results["get_frames"]["frame_ids"] == ["f0"]
    assert results["get_coverage"]["data"]["observed_frames"] == 2


def test_read_tools_cannot_change_the_database(db):
    store = Store(db, read_only=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.delete_stream("test")
    store.close()


def test_old_turns_are_trimmed():
    messages = []
    for i in range(10):
        messages += [
            HumanMessage(f"q{i}"), call("get_alerts"), ToolMessage("x", tool_call_id="c"),
            AIMessage(f"a{i}"),
        ]  # fmt: skip
    kept = [m.content for m in recent_messages(messages)]
    assert kept[:8] == ["q5", "a5", "q6", "a6", "q7", "a7", "q8", "a8"]
    assert kept[8:] == ["q9", "", "x", "a9"]


def test_coverage_periods_show_the_gap(db, site):
    store = Store(db, read_only=True)
    periods = coverage_periods(store, site, "test", "car_park_west")
    store.close()
    assert [(p["state"], p["frames"]) for p in periods] == [("observed", 2), ("unusable", 1)]


def test_summary_uses_a_template_if_the_model_fails(db, site):
    store = Store(db, read_only=True)
    facts = summary_facts(store, site, "test")
    store.close()
    text, by_model = write_summary(FakeModel(openai.OpenAIError("down")), facts)
    assert "grey car" in text
    assert not by_model
    assert "1 unverified person down" in text
    assert "Car park (west): 2 of 3" in text


@pytest.fixture
def facts(db, site):
    store = Store(db, read_only=True)
    result = summary_facts(store, site, "test")
    store.close()
    return result


def test_summary_model_gets_what_happened(facts):
    good = "A grey car was parked, with 1 unverified alert and limited coverage."
    model = FakeModel(AIMessage(good))
    assert write_summary(model, facts) == (good, True)
    prompt = model.seen[0][0].content
    assert "Grey car parked" in prompt
    assert "timeline" in prompt


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "A car parked. A person walked.",
        "A car parked.\nNo alerts.",
        "There were 987 cars with limited coverage.",
        "A grey car was parked.",  # coverage was limited, but it doesn't say so
    ],
)
def test_bad_summary_gets_one_retry_then_a_template(facts, bad):
    good = "A grey car was parked, with limited coverage."
    assert write_summary(FakeModel(AIMessage(bad), AIMessage(good)), facts) == (good, True)
    text, by_model = write_summary(FakeModel(AIMessage(bad), AIMessage(bad)), facts)
    assert not by_model
    assert "1 unverified person down" in text


def test_what_objects_question_then_a_follow_up(make):
    analyst = make(
        call("list_objects"), answer(["f0"], text="A grey car and a person."),
        call("get_timeline"), answer(["f0"], text="The car was seen first."),
    )  # fmt: skip
    assert analyst.ask("What objects were in the video?", "t").verified
    found = analyst.llm.seen[1][-1].content
    assert "grey car" in found and "person in a white top" in found
    assert analyst.ask("Which was seen first?", "t").verified
    assert analyst.llm.seen[2][1].content == "What objects were in the video?"


def test_summary_cannot_claim_limited_coverage_when_everything_was_seen(facts):
    full = facts | {"coverage_limited": False}
    bad = AIMessage("A grey car was parked with limited coverage.")
    model = FakeModel(bad, AIMessage("A grey car was parked."))
    assert write_summary(model, full) == ("A grey car was parked.", True)
    assert "don't say coverage was limited" in model.seen[0][0].content
    assert not write_summary(FakeModel(bad, bad), full)[1]


def test_full_coverage_is_worked_out_by_code(site, run, store):
    run.send(0, "No activity")
    assert summary_facts(store, site, "test")["coverage_limited"] is False
    run.send(1, "No activity", "west")
    assert summary_facts(store, site, "test")["coverage_limited"] is True


def test_none_is_not_a_useful_answer(make):
    full = "No action is needed."
    analyst = make(call("get_alerts"), answer(text="None"), answer(text=full))
    assert analyst.ask("What action do you recommend, and why?", "t").answer == full


def test_action_needs_a_reason(make, db):
    no_reason = ACTION | {"action_reason": " "}
    analyst = make(
        call("get_alerts"), answer(["f1"], **no_reason), answer(["f1"], **no_reason)
    )
    result = analyst.ask("What action do you recommend?", "t")
    assert (result.verified, result.proposal) == (False, None)
    assert saved_actions(db) == []


def test_action_can_cover_the_whole_site(make, db):
    whole_site = ACTION | {"action_zone": "whole_site"}
    analyst = make(call("get_alerts"), answer(["f1"], **whole_site))
    assert analyst.ask("What action do you recommend?", "t").proposal["zone"] == "whole_site"
    assert "Whole site" in analyst.decide(True, "t").note
    assert "whole_site (Whole site)" in analyst.llm.seen[0][0].content


@pytest.mark.parametrize("place", ["Whole site", "whole_site", " WHOLE SITE "])
def test_action_place_can_be_a_name_or_an_id(make, place):
    analyst = make(call("get_alerts"), answer(["f1"], **(ACTION | {"action_zone": place})))
    assert analyst.ask("What do you recommend?", "t").proposal["zone"] == "whole_site"


def test_missing_action_place_can_be_fixed_after_a_plain_text_reply(make):
    missing = ACTION | {"action_zone": ""}
    analyst = make(
        call("get_alerts"), AIMessage("Notify a guard."),
        answer(["f1"], **missing), answer(["f1"], **ACTION),
    )  # fmt: skip
    assert analyst.ask("What do you recommend?", "t").proposal["zone"] == "car_park_west"


def test_plain_text_reply_still_leaves_one_retry_for_a_bad_source(make):
    analyst = make(
        call("get_alerts"), AIMessage("One alert."), answer(["f999"]), answer(["f1"])
    )
    assert analyst.ask("Any alerts?", "t").verified
