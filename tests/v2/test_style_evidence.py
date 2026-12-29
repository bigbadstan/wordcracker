"""Ranked authors come directly from the Burrows comparison, including cache hits."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scripts.v2 import cache, numeric_audit, rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner import research
from scripts.v2.planner.entities import Entities
from scripts.v2.planner.plan import build
from scripts.v2.tools.authors.author_profile import author_influences
from scripts.v2.view_types import DataValidity


QUESTION = "Кто похож по стилю на Конан Дойла?"
DOYLE = "Doyle, Arthur Conan"


def _plan(name=DOYLE, alias="дойл", n=3, intent="author_closest"):
    return build(intent, Entities(author_label=alias, author_regex="^" + name, top_n=n))


def _row(author, delta, n):
    return {"author": author, "delta": delta, "books_in_training": n}


def _result(plan):
    data = {"pivot_author": DOYLE, "pivot_books_in_training": 41,
            "top": [_row("Poe, Edgar Allan", .3000, 13), _row("Burney, Fanny", .405, 7),
                    _row("Wells, H. G. (Herbert George)", .4921, 39)],
            "similarity_confidence": "high", "_render_note": "LEAK"}
    step, = plan.steps
    return ToolResult.success(step.tool, data, query=step.args.copy())


def _render(plan, result, q=QUESTION):
    text = render_evidence(plan, [result], question=q)
    assert text
    report = numeric_audit.audit_numbers(text, [result.to_dict()], intent=plan.intent)
    assert not report.mismatches, report.mismatches
    return text


def test_real_vectors_and_v2_filter_keep_the_pivot_out_of_ranked_rows_and_in_the_next_turn():
    plan = _plan("Doyle,")
    vectors = dict(authors=[DOYLE, "Various", "Poe, Edgar Allan", "Burney, Fanny", "Wells, H. G."],
                   vectors=np.array([[0., 0.], [.1, .1], [.34, .26], [.4, .41], [.49, .4942]]),
                   book_counts=[41, 200, 13, 7, 39])
    with patch("scripts.rag_tools._burrows_load", return_value=vectors):
        result = author_influences(**plan.steps[0].args)
    assert result.ok and len(result.data["top"]) == 3
    text = _render(plan, result)
    assert DOYLE in text.split("\n\n")[0] and "41" in text
    assert "Various" not in text and "Poe, Edgar Allan | 0.3000 | 13" in text
    assert text.index("0.3000") < text.index("0.4050") < text.index("0.4921")
    assert "Burrows Delta" in text and "меньше" in text and "больше" in text
    assert "влияни" in text and "не доказывает" in text and "0.5" not in text
    assert "Jaccard" not in text and "уверенност" not in text.lower()
    replay = cache._from_payload(result.to_dict(), tool=result.tool, stale=False)
    assert _render(plan, replay) == text
    assert rag_v2._dispatch_render(QUESTION, plan, [replay], model="", ollama_host="")[0] == text
    source = research.Turn().finish(plan, [result], False)["result"]
    assert "Какие книги этого автора подойдут мне на B2?" in text
    followup = research.Turn(source=source).resolve("Какие книги этого автора подойдут мне на B2?")
    assert followup.intent == "learning_books"
    assert followup.steps[0].args["author_regex"] == "^" + DOYLE


def test_actual_contract_fixture_english_and_close_distances():
    plan = _plan("Austen,", "austen", 10)
    fixtures = Path(__file__).resolve().parents[2] / "scripts/v2/contracts/fixtures"
    path = fixtures / "scripts.rag_tools.author_influences.json"
    raw = json.loads(path.read_text(encoding="utf8"))
    with patch("scripts.rag_tools.author_influences", return_value=raw):
        result = author_influences(**plan.steps[0].args)
    text = _render(plan, result, "Who writes like Jane Austen?")
    assert "Austen, Jane" in text.split("\n\n")[0] and "27" in text
    assert "Hubback, Mrs. (Catherine-Anne Austen) | 0.4572 | 5" in text
    assert "Sandham, Elizabeth | 0.6334 | 4" in text
    assert "lower" in text.lower() and "higher" in text.lower() and "influence" in text
    assert "this author" in text and "B2" in text
    for row in raw["top"]:
        row["delta"] = 0.34
    with patch("scripts.rag_tools.author_influences", return_value=raw):
        result = author_influences(**plan.steps[0].args)
    assert result.data["similarity_confidence"] == "low"
    text = _render(plan, result, "Who writes like Jane Austen?")
    assert "0.3400" in text and "little" in text.lower()
    assert "0.5" not in text and "confidence" not in text.lower()


@pytest.mark.parametrize("intent", ["author_closest", "author_influences"])
def test_escaped_initials_and_zero_distances(intent):
    pivot = "Lovecraft, H. P. (Howard Phillips)"
    p = _plan(pivot, "lovecraft", 1, intent)
    result = _result(p)
    result.data.update(pivot_author=pivot, top=[_row("Poe, Edgar Allan", 0, 13)])
    text = _render(p, result)
    assert pivot in text and "0.0000" in text and "LEAK" not in text
    if intent == "author_influences":
        assert "B2" not in text


def test_titled_catalogue_pivot_survives_the_suggested_followup_without_merging_namesakes():
    name = "Tolstoy, Leo, graf"
    plan = _plan("Tolstoy,", "tolstoy")
    r = _result(plan)
    r.data["pivot_author"] = name
    source = research.Turn().finish(plan, [r], False)["result"]
    question = "Which books by this author are suitable for B2?"
    assert question in _render(plan, r, "Who writes like Leo Tolstoy?")
    p = research.Turn(source=source).resolve(question)
    assert p.intent == "learning_books"
    step, *_ = p.steps
    assert step.args["author_regex"] == "^" + name
    rows = [{"author": name, "title": "Book", "id": "PG1", "downloads": 11},
            {"author": "Tolstoy, Leo, Jr.", "title": "Wrong", "id": "PG2", "downloads": 13}]
    books = ToolResult.success(step.tool, {"top": rows, "lang": "en", "author_regex": "^" + name},
                               query=step.args)
    score = ToolResult.success("book_readability", {"author": name, "id": "PG1", "pg_id": "PG1",
                               "flesch_reading_ease": 53, "cefr_heuristic": "B2"}, query={"pg_id": "PG1"})
    text = render_evidence(p, [books, score], question=question)
    assert name in text and "Start with **Book**" in text and "Wrong" not in text


@pytest.mark.parametrize("bad", [
    "wrong-author", "prefix", "wrong-query", "wrong-tool", "bad-rank", "wrong-count",
    "negative", "nan", "broken", "missing", "duplicate", "self", "incomplete", "failed", "empty", "bad-author",
])
def test_missing_or_corrupt_ranking_does_not_invite_a_model_guess(bad):
    plan = _plan()
    r = _result(plan)
    rows = r.data["top"]
    if bad == "wrong-author":
        r.data["pivot_author"] = "Wilde, Oscar"
    elif bad == "prefix":
        r.data["pivot_author"] = "Doyle, Arthur Conanston"
    elif bad == "wrong-query":
        r.query["author_regex"] = "^Wilde,"
    elif bad == "wrong-tool":
        r.tool = "author_attribution"
    elif bad == "bad-author":
        rows[1]["author"] = None
    elif bad == "bad-rank":
        rows.reverse()
    elif bad == "wrong-count":
        rows[0]["books_in_training"] = True
    elif bad == "negative":
        rows[0]["delta"] = -2
    elif bad == "nan":
        rows[1]["delta"] = float("nan")
    elif bad == "broken":
        r.data_validity = DataValidity.BROKEN
    elif bad == "missing":
        del r.data["pivot_books_in_training"]
    elif bad == "duplicate":
        rows[1]["author"] = rows[0]["author"]
    elif bad == "self":
        rows[1]["author"] = DOYLE
    elif bad == "incomplete":
        del rows[2]["delta"]
    elif bad == "failed":
        r = ToolResult.fail("author_influences", "not_found", "LEAK")
    elif bad == "empty":
        rows.clear()
    text = render_evidence(plan, [r], question=QUESTION)
    assert text and "Poe" not in text and "LEAK" not in text and "B2" not in text
    assert "Wilde" not in text and "|" not in text
    assert render_evidence(plan, [], question=QUESTION)
