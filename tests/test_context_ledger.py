"""Exact action ledger and fair-share compaction input."""

import json

from src.context import ledger
from src.context.contextbuilder import ContextBuilder
from src.models.ContextEvent import ContextEvent, ContextRole, ContextType
from tests.test_context_continuity import SummaryModel, build, exchange


def call(call_id, name, **arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def receipt(call_id, name, success=True, summary="", effects=(), evidence=None):
    payload = {"success": success}
    if summary:
        payload["summary"] = summary
    if effects:
        payload["effects"] = [dict(action=a, target=t) for a, t in effects]
    if evidence is not None:
        payload["evidence"] = evidence
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "tool_name": name,
        "content": json.dumps(payload),
    }


def group(calls, *receipts):
    return [{"role": "assistant", "content": "", "tool_calls": calls}, *receipts]


def test_effects_commands_and_failures_are_recorded_exactly():
    groups = [
        group(
            [call("a", "edit_file", file_path="src/app.py")],
            receipt("a", "edit_file", effects=[("modify", "src/app.py")]),
        ),
        group(
            [call("b", "command_exec", command="pytest -q")],
            receipt("b", "command_exec", evidence={"exit_code": 0}),
        ),
        group(
            [call("c", "command_exec", command="make build")],
            receipt("c", "command_exec", success=False, summary="exit 2: no rule"),
        ),
        group(
            [call("d", "readfile", path="README.md")],
            receipt("d", "readfile", effects=[("inspect", "README.md")]),
        ),
    ]
    assert ledger.receipt_lines(groups) == [
        "- modify src/app.py",
        "- ran `pytest -q`: ok exit_code=0",
        "- FAILED command_exec(make build): exit 2: no rule",
    ]


def test_reads_and_unparseable_receipts_are_not_recorded():
    broken = {"role": "tool", "tool_call_id": "x", "content": "not json"}
    groups = [group([call("x", "grep", pattern="foo")], broken)]
    assert ledger.receipt_lines(groups) == []


def test_receipt_is_paired_by_call_id_not_position():
    groups = [
        group(
            [call("a", "edit_file", file_path="a.py"), call("b", "edit_file", file_path="b.py")],
            receipt("b", "edit_file", success=False, summary="no match"),
            receipt("a", "edit_file", effects=[("modify", "a.py")]),
        )
    ]
    assert ledger.receipt_lines(groups) == [
        "- FAILED edit_file(b.py): no match",
        "- modify a.py",
    ]


def test_summary_roundtrip_and_plain_summary():
    text = ledger.join_summary("narrative", ["- modify a.py", "- modify b.py"])
    assert ledger.split_summary(text) == ("narrative", ["- modify a.py", "- modify b.py"])
    assert ledger.split_summary("only narrative") == ("only narrative", [])
    assert ledger.join_summary("only narrative", []) == "only narrative"


def test_merge_keeps_newest_position_and_drops_oldest_first():
    merged = ledger.merge(["- a", "- b", "- c"], ["- a", "- d"], 1000)
    assert merged == ["- b", "- c", "- a", "- d"]
    # Each line costs len + 1 (newline): 7 apiece, so 14 holds exactly two.
    capped = ledger.merge(["- aaaa", "- bbbb", "- cccc"], ["- dddd"], 14)
    assert capped == ["- cccc", "- dddd"]
    assert ledger.merge(["- aaaa", "- bbbb", "- cccc"], ["- dddd"], 13) == ["- dddd"]
    assert ledger.merge([], [], 100) == []


def test_fair_cap_never_cuts_short_items_and_respects_total():
    assert ledger.fair_cap([10, 20, 30], 100) is None
    lengths = [50, 5000, 8000, 30]
    cap = ledger.fair_cap(lengths, 1000)
    assert sum(min(n, cap) for n in lengths) <= 1000
    assert sum(min(n, cap + 1) for n in lengths) > 1000  # the largest such cap
    assert cap > 30  # the short items are untouched


def builder_with(model, **context):
    config = {"context": {"max_prompt_tokens": 6000, "compaction_trigger_ratio": 0.5, **context}}
    return ContextBuilder(config, model)


def test_compaction_input_keeps_every_exchange_instead_of_cutting_the_middle():
    builder = builder_with(SummaryModel())
    messages = [
        {"role": "tool", "content": f"result-{i} " + "z" * 20000 + f" END-{i}"}
        for i in range(30)
    ]
    text = builder._serialize_for_compaction(messages, max_chars=20000)
    assert len(text) <= 20000 + 2000  # separators and omission markers
    for i in range(30):
        assert f"Message {i + 1} (tool)" in text
        assert f"result-{i} " in text and f"END-{i}" in text  # head and tail both survive


def test_short_messages_are_not_trimmed():
    builder = builder_with(SummaryModel())
    messages = [{"role": "user", "content": "short"}] * 5 + [
        {"role": "tool", "content": "q" * 50000}
    ]
    text = builder._serialize_for_compaction(messages, max_chars=5000)
    assert text.count('"short"') == 5
    assert len(text) <= 5000 + 300


def test_checkpoint_contains_exact_ledger_and_is_not_rewritten_by_the_summarizer():
    model = SummaryModel()
    builder = builder_with(model)
    first = ContextEvent(role=ContextRole.USER, type=ContextType.MESSAGE, content="Build", step=1)
    events = [first]
    for i in range(1, 13):
        events.extend(exchange(i, filename=f"file{i}.txt"))
    build(builder, events, first)
    narrative, lines = ledger.split_summary(builder._history_summary)
    assert narrative == "Historical checkpoint: no files existed at the start."
    assert "- add file1.txt" in lines  # exact facts, independent of what the model wrote
    # Grow history so a second compaction runs: the model must not be shown the ledger.
    for i in range(13, 26):
        events.extend(exchange(i, filename=f"file{i}.txt"))
    model.inputs.clear()
    build(builder, events, first)
    assert model.inputs, "expected a second compaction"
    seen = json.dumps(model.inputs)
    assert "Previous historical summary" in seen
    assert "Action ledger" not in seen
    narrative, lines = ledger.split_summary(builder._history_summary)
    assert "- add file1.txt" in lines and any(l.startswith("- add file2") for l in lines)


def test_summary_with_ledger_stays_within_the_target_budget():
    model = SummaryModel()
    builder = builder_with(model, compaction_target_tokens=512)
    first = ContextEvent(role=ContextRole.USER, type=ContextType.MESSAGE, content="Build", step=1)
    events = [first]
    for i in range(1, 40):
        events.extend(exchange(i, filename=f"a/very/long/path/to/module_{i}.py"))
    build(builder, events, first)
    limit = int(builder.compaction_target_tokens * builder.tokenbudget.chars_per_token * 0.8)
    assert len(builder._history_summary) <= limit + len(ledger.MARKER)
