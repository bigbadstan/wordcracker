"""Routing must preserve explicit metrics and ask when a metric is missing."""
from unittest.mock import patch

import pandas as pd
import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.entity_resolver_v6 import prominence
from scripts.v2.planner import entities, intent, plan, router
from scripts.v2.tools.authors.author_metadata import author_metadata


@pytest.fixture
def catalogue():
    metadata = pd.DataFrame([
        {"author": name, "id": n, "downloads": n * 100, "title": f"Book {n}",
         "language": "en", "authoryearofbirth": None, "authoryearofdeath": None}
        for n, name in enumerate([
            "Wodehouse, C. N. (Charles Nourse)",
            "Wodehouse, P. G. (Pelham Grenville)",
            "Wells, H. G.", "Wells, Basil",
        ], start=1)
    ])
    with patch.dict(prominence._prom_state, data=None), \
            patch("scripts.rag_tools._metadata_df", return_value=metadata):
        yield


@pytest.mark.parametrize("question,tool,expected", [
    ("самые частотные слова в «Dracula»", "top_ngrams_by_book", {"pg_id": "PG345", "n": 1}),
    ("частотные слова в «Frankenstein»", "top_ngrams_by_book", {"pg_id": "PG84", "n": 1}),
    ('частые слова в "Дракуле"', "top_ngrams_by_book", {"pg_id": "PG345"}),
    ("Most frequent words in “Dracula”", "top_ngrams_by_book", {"pg_id": "PG345"}),
    ("частотные слова в Dracula", "top_ngrams_by_book", {"pg_id": "PG345"}),
    ("характерные слова в «Dracula»", "affinity_by_book", {"pg_id": "PG345"}),
    ("кто самый популярный автор", None, {}),
    ("Какой автор самый популярный?", None, {}),
    ("Who is the most popular author?", None, {}),
    ("самый популярный автор по скачиваниям", "top_authors_by", {"metric": "downloads"}),
    ("самый популярный автор по числу книг", "top_authors_by", {"metric": "books"}),
    ("самый популярный автор по числу скачиваний книг", "top_authors_by", {"metric": "downloads"}),
    ("когда родился Wodehouse", "author_metadata", {"author_regex": r"^Wodehouse, P\. G\."}),
    ("когда родился Вудхаус", "author_metadata", {"author_regex": r"^Wodehouse, P\. G\."}),
    ("When was P. G. Wodehouse born?", "author_metadata", {"author_regex": r"^Wodehouse, P\. G\."}),
    ("Год рождения C. N. Wodehouse", "author_metadata", {"author_regex": r"^Wodehouse, C\. N\."}),
    ("когда родился Charles Nourse Wodehouse", "author_metadata", {"author_regex": r"^Wodehouse, C\. N\."}),
])
def test_explicit_routes_without_llm(catalogue, question, tool, expected):
    def dispatch(name, args, **kwargs):
        return ToolResult.success(name, {"top": []}, query=args)

    with patch("scripts.v2.planner.llm_intent.classify_and_extract", return_value=None) as classify, \
            patch("scripts.v2.planner.llm_planner.plan_query", return_value=None) as llm, \
            patch("scripts.v2.tool_registry.dispatch", side_effect=dispatch) as run, \
            patch.object(router, "dispatch", run), \
            patch.object(rag_v2.obs_mod, "log_request"), \
            patch.object(rag_v2, "_dispatch_render", return_value=("ok", {"deterministic": True})):
        streamed = list(rag_v2.ask_stream(question, skip_render=True))
        result = rag_v2.ask(question)
    classify.assert_not_called()
    llm.assert_not_called()
    if tool:
        assert run.call_count == 2
        for call in run.call_args_list:
            assert call.args[0] == tool and expected.items() <= call.args[1].items()
    else:
        run.assert_not_called()
        assert result["intent"] == "clarify"
        prompt = next(event["question"] for event in streamed if event["event"] == "clarify")
        assert "книг" in prompt and "скачив" in prompt and prompt == result["answer"]


def test_other_ambiguous_surnames_still_clarify(catalogue):
    question = "когда родился Wells"
    p = plan.build(intent.classify(question).label, entities.extract(question))
    assert p.authoritative_clarify and "Wells, Basil" in p.clarify_question


@pytest.mark.parametrize("query,name,birth", [
    ("когда родился Wodehouse", "Wodehouse, P. G. (Pelham Grenville)", 1881),
    ("когда родился C. N. Wodehouse", "Wodehouse, C. N. (Charles Nourse)", None),
])
def test_metadata_identifies_one_writer(catalogue, query, name, birth):
    p = plan.build(intent.classify(query).label, entities.extract(query))
    result = author_metadata(**p.steps[0].args)
    assert result.data["authors_matched"] == [name]
    assert result.view.payload["author_canonical"] == name
    assert result.view.payload["birth_year"] == birth


def test_metadata_normalizes_expanded_resolver_key(catalogue):
    e = entities.Entities(author_regex="^Wodehouse, P. G. (Pelham Grenville)",
                          raw_misc={"raw_text": "когда родился Вудхаус"})
    p = plan.build("author_metadata", e)
    result = author_metadata(**p.steps[0].args)
    assert result.data["authors_matched"] == ["Wodehouse, P. G. (Pelham Grenville)"]
