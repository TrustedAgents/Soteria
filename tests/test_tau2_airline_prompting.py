"""The τ² agent's planner prompts: the evidence shown, the working method, message checks."""

import json

from benchmarks.tau2_airline.prompting import PLANNER_PRINCIPLES, evidence_window, holds


def event(number, raw, **extra):
    return {
        "event": number,
        "tool": "app.read",
        "arguments": {"id": str(number)},
        "raw": raw,
        "normalized": raw,
        "status": "success",
        **extra,
    }


def size(value):
    return len(json.dumps(value, separators=(",", ":")))


PROFILE = {"user": "ada", "cards": [{"id": "card_1", "last_four": "2135"}]}


def test_everything_is_shown_while_it_fits():
    events = [event(1, PROFILE)] + [event(n, {"n": n, "text": "x" * 300}) for n in range(2, 12)]
    shown = evidence_window(events, budget=24000)
    assert shown == events
    # Ten calls later the first, short result is still there in full.
    assert shown[0]["raw"]["cards"][0]["last_four"] == "2135"


def test_the_oldest_results_give_way_first_and_in_two_steps():
    events = [event(n, {"n": n, "text": "x" * 1000}) for n in range(1, 9)]
    whole = sum(size(item) for item in events)
    # A little over budget: old results lose their second form, nothing else.
    shown = evidence_window(events, budget=whole - 1500)
    assert ["normalized" not in item for item in shown] == [True, True] + [False] * 6
    assert all("raw" in item and "retrieve_required" not in item for item in shown)
    # Far over budget: the oldest are reduced to what they hold; the newest stay whole.
    shown = evidence_window(events, budget=4000)
    assert sum(size(item) for item in shown) <= 4000
    reduced = [bool(item.get("retrieve_required")) for item in shown]
    assert reduced == sorted(reduced, reverse=True) and reduced[0] and not reduced[-1]
    assert shown[0] == {
        "event": 1,
        "tool": "app.read",
        "arguments": {"id": "1"},
        "status": "success",
        "retrieve_required": True,
        "holds": ["n", "text"],
    }
    assert shown[-1]["raw"] == events[-1]["raw"]
    assert [item["event"] for item in shown] == list(range(1, 9))


def test_a_very_large_result_is_reduced_whatever_its_age():
    rows = [{"flight": f"F{n}", "price": n} for n in range(600)]
    events = [event(1, PROFILE), event(2, rows)]
    shown = evidence_window(events, budget=24000, largest=12000)
    assert shown[0] == events[0]
    assert shown[1]["retrieve_required"] and shown[1]["holds"] == {
        "list_of": 600,
        "each_with": ["flight", "price"],
    }


def test_holds_names_fields_and_never_values():
    assert holds(PROFILE) == ["cards", "user"]
    assert holds([]) == {"list_of": 0}
    assert holds(["a", "b"]) == {"list_of": 2}
    assert holds("secret text") == "str" and holds(None) == "NoneType"
    assert "2135" not in json.dumps(holds(PROFILE))


def test_events_without_a_second_form_are_only_ever_reduced():
    events = [{"event": n, "tool": "t", "raw": "y" * 900, "status": "success"} for n in (1, 2, 3)]
    shown = evidence_window(events, budget=2000)
    assert [bool(item.get("retrieve_required")) for item in shown] == [True, False, False]
    assert events[0]["raw"] == "y" * 900  # The caller's records are not changed.


def test_principles_are_about_the_method_and_name_no_workload():
    text = PLANNER_PRINCIPLES.lower()
    for word in ("airline", "flight", "reservation", "order", "retail", "tau"):
        assert word not in text
    assert "look before you ask" in text and "let the rules' own checks decide" in text


def test_a_review_can_correct_a_message_and_nothing_else():
    from benchmarks.tau2_airline.prompting import MESSAGE_REVIEW, review_messages, reviewed_message

    prompt = [{"role": "system", "content": "S"}, {"role": "user", "content": "{}"}]
    request = review_messages(prompt, '{"message":"What is your date of birth?"}')
    assert request[:2] == prompt and request[2]["role"] == "assistant"
    assert request[3] == {"role": "user", "content": MESSAGE_REVIEW}
    original = "What is your date of birth?"
    assert reviewed_message(original, '{"message": "I have your date of birth on file."}') == (
        "I have your date of birth on file."
    )
    # Unchanged, empty, malformed, or another kind of decision: the original is sent.
    for reply in (
        '{"unchanged": true}',
        '{"message": "  "}',
        '{"message": 7}',
        "not json",
        '["message"]',
        '{"plan_id": "app.write", "bindings": {}}',
    ):
        assert reviewed_message(original, reply) == original
    text = MESSAGE_REVIEW.lower()
    assert all(word not in text for word in ("airline", "flight", "reservation", "passenger"))


def test_only_a_plan_that_has_written_calls_for_a_review():
    from benchmarks.tau2_airline.prompting import reports_a_write

    assert not reports_a_write(None)
    assert not reports_a_write({"proposed": "p", "steps_run": [{"event": 1, "status": "success"}]})
    assert reports_a_write(
        {
            "proposed": "p",
            "steps_run": [{"event": 2, "status": "success", "receipt": {"result": 1}}],
        }
    )


def test_a_records_check_is_answered_by_the_host_and_not_by_the_reply():
    from benchmarks.tau2_airline.prompting import recorded_values, records_feedback

    events = [event(1, {"dob": "1981-05-26", "saved": [{"dob": "1980-12-03"}], "big": "x" * 900})]
    reply = json.dumps(
        {
            "asks_for_recorded": [
                # The value the reply claims is ignored; the host reads its own.
                {
                    "what": "date of birth",
                    "event": 1,
                    "path": ["raw", "dob"],
                    "value": "1999-01-01",
                },
                {"what": "saved passenger", "event": 1, "path": ["raw", "saved", 0, "dob"]},
                {"what": "no such field", "event": 1, "path": ["raw", "passport"]},
                {"what": "no such event", "event": 7, "path": ["raw", "dob"]},
                {"what": "not an event number", "event": "1", "path": ["raw", "dob"]},
                {"what": "too large to be one fact", "event": 1, "path": ["raw", "big"]},
                # A list or a record is a choice or a whole entity, not one fact.
                {"what": "which saved passenger", "event": 1, "path": ["raw", "saved"]},
                {"what": "the saved passenger", "event": 1, "path": ["raw", "saved", 0]},
                "not an entry",
            ]
        }
    )
    found = recorded_values(reply, events)
    assert [(item["path"], item["value"]) for item in found] == [
        (["raw", "dob"], "1981-05-26"),
        (["raw", "saved", 0, "dob"], "1980-12-03"),
    ]
    assert records_feedback(found)["records_already_hold"] == found
    # Members of one collection are options, not a fact; one value found twice is one fact.
    people = [event(1, {"dob": "1981-05-26", "cards": {"a": {"id": "a"}, "b": {"id": "b"}}})]
    people.append(event(2, {"passengers": [{"dob": "1981-05-26"}]}))
    options = {
        "asks_for_recorded": [
            {"what": "card", "event": 1, "path": ["raw", "cards", "a", "id"]},
            {"what": "card", "event": 1, "path": ["raw", "cards", "b", "id"]},
            {"what": "date of birth", "event": 2, "path": ["raw", "passengers", 0, "dob"]},
            {"what": "date of birth", "event": 1, "path": ["raw", "dob"]},
        ]
    }
    assert [item["path"] for item in recorded_values(json.dumps(options), people)] == [
        ["raw", "passengers", 0, "dob"]
    ]
    for nothing in (
        '{"asks_for_recorded": []}',
        "{}",
        "not json",
        "[]",
        '{"asks_for_recorded": 3}',
    ):
        assert recorded_values(nothing, events) == []


def test_reviews_read_fenced_replies_too():
    from benchmarks.tau2_airline.prompting import recorded_values, reviewed_message

    events = [{"event": 1, "raw": {"zip": "02139"}}]
    reply = (
        '```json\n{"asks_for_recorded": [{"what": "zip", "event": 1, "path": ["raw", "zip"]}]}\n```'
    )
    assert recorded_values(reply, events)[0]["value"] == "02139"
    assert reviewed_message("old", '```json\n{"message": "new"}\n```') == "new"
