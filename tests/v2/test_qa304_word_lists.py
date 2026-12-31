"""QA 3.0.4 (2026-12-31), WC-01…WC-04. Requests and figures come from the report."""
import copy

import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import ToolResult
from scripts.v2.critic import CriticVerdict, annotate_answer
from scripts.v2.evidence_render import render_evidence
from scripts.v2.planner.entities import extract
from scripts.v2.planner.intent import classify
from scripts.v2.planner.plan import build
from scripts.v2.planner.research import Turn, validate

TITLE = "The Picture of Dorian Gray"
BOOK = {"intent": "book_lookup", "book_id": "PG174", "book_title": TITLE}
AUSTEN = {"intent": "author_vocab", "author_label": "остин", "top_n": 5}
WORDS = ["think", "sure", "happy", "wish", "attachment"]
ROWS = [dict(zip(("word", "author_count", "corpus_count", "g2", "log_ratio", "rel_freq"), r)) for r in (
    ("think", 2155, 2022474, 1602.29, 1.452, 2.73),
    ("sure", 1090, 762553, 1248.28, 1.876, 3.67),
    ("happy", 807, 468496, 1150.59, 2.146, 4.42),
    ("wish", 874, 587623, 1051.85, 1.934, 3.82),
    ("attachment", 268, 41113, 1007.50, 4.073, 16.73),
)]


def context(scope, words=(), selected=()):
    return {"version": 1, "source": {"id": "r17", "words": list(words), "scope": dict(scope)},
            "selected": list(selected)}


def fresh(question):
    turn = Turn.read({"version": 1, "source": None})
    return turn.resolve(question) or build(classify(question).label, extract(question))


def affinity(plan, rows=ROWS):
    args = plan.steps[0].args
    data = {"author_regex": args["author_regex"], "top": copy.deepcopy(rows), "words": copy.deepcopy(rows),
            "top_returned": len(rows), "top_requested": args["top"], "sort_by": "keyness",
            "effective_min_corpus_count": 500, "min_ll": 15.13, "exclude_stopwords": True, "clean": True}
    return ToolResult.success("affinity_by_author", data, query={**args, "min_author_count": 5})


# ---------- WC-01 ----------

@pytest.mark.parametrize("question,level,translated", [
    (f"Дай 5 полезных слов из книги {TITLE} Оскара Уайльда для уровня B1 с переводом на русский.", "B1", True),
    (f"Дай 5 полезных слов из книги {TITLE} Оскара Уайльда с переводом на русский.", None, True),
    (f"Дай 5 полезных слов из книги {TITLE} Оскара Уайльда.", None, False),
])
def test_words_from_a_named_book(question, level, translated):
    plan = fresh(question)
    assert plan.intent == "learning"
    assert plan.steps[0].args["scope"] == {"book": "PG174"} and plan.steps[0].args["top"] == 5
    assert [s.tool for s in plan.steps[1:]] == ["enrich_word"] * (5 if translated else 0)
    assert plan.entities.country is None and plan.entities.cefr == level


def test_words_from_the_selected_book():
    question = "Дай 5 полезных слов из этой книги для уровня B1 с переводом на русский."
    turn = Turn.read(context(BOOK))
    plan = turn.resolve(question)
    assert plan.steps[0].args["scope"] == {"book": "PG174"} and len(plan.steps) == 6
    assert turn.action == "edit"
    # Without a selected book there is nothing to guess from.
    assert fresh(question).needs_clarify


def test_unrecognised_title_never_uses_the_selected_book():
    plan = Turn.read(context(BOOK)).resolve("Дай 5 полезных слов из книги «Незнакомое название»")
    assert plan is None or plan.steps == [] or plan.steps[0].args.get("scope") != {"book": "PG174"}


@pytest.mark.parametrize("question", ["Посоветуй книги русских авторов для B1", "книги русских писателей"])
def test_author_origin_still_filters_books(question):
    assert extract(question).country == "RU"


@pytest.mark.parametrize("question,intent", [
    ("Топ-5 характерных прилагательных в \"The Picture of Dorian Gray\"", "book_vocab"),
    ("Какие книги Оскара Уайльда есть в базе?", "author_lookup"),
])
def test_neighbouring_requests_keep_their_route(question, intent):
    assert classify(question).label == intent


def _study(translations):
    plan = fresh(f"Дай 5 полезных слов из книги {TITLE} для уровня B1 с переводом на русский.")
    names = ["misshapen", "hansom", "carbuncles", "listlessly", "marred"]
    rows = [{"word": w, "lemma": w, "pos": "PRON", "scope_count": 9 - i, "corpus_count": 3000 + i}
            for i, w in enumerate(names)]
    source = ToolResult.success("learning_words", {"results": rows, "band": {
        "min_corpus": 100, "max_corpus": 10000}}, query=plan.steps[0].args)
    results = [source]
    for w in names:
        if w in translations:
            results.append(ToolResult.success("enrich_word", {
                "word": w, "pos": "adj", "translation_ru": translations[w], "definition_en": f"About {w}.",
                "example_sentence": "", "translation_source": "model"}, query={"word": w}))
        else:
            results.append(ToolResult.fail("enrich_word", "timeout", "slow", query={"word": w}))
    return plan, results, names


def test_study_words_are_joined_in_order_and_saved_with_the_edition():
    plan, results, names = _study({w: "п" + w for w in ("misshapen", "hansom", "carbuncles", "listlessly", "marred")})
    answer = render_evidence(plan, results, question="Дай слова")
    rows = [line for line in answer.splitlines() if line.startswith("|")][2:]
    assert [r.split("|")[1].strip() for r in rows] == names
    assert "PG174" in answer and "Уровень CEFR отдельных слов не проверялся" in answer
    assert answer.count("предложила модель") == 1 and "example_sentence" not in answer
    # The numeric audit must not «repair» the exact table or its thresholds.
    reviewed = rag_v2._review_render(answer, results, plan.intent, None, {"deterministic": True})[0]
    assert reviewed == answer
    saved = Turn().finish(plan, results, False, answer=answer)["result"]
    assert saved["words"] == names and saved["scope"] == {**BOOK, "cefr": "B1"}
    assert len(saved["tables"]) == 1
    validate(context(saved["scope"], saved["words"]))


def test_missing_translation_is_a_gap():
    plan, results, _ = _study({"hansom": "кэб"})
    answer = render_evidence(plan, results, question="Дай слова")
    assert "Не удалось получить перевод — misshapen, carbuncles, listlessly, marred." in answer


# ---------- WC-02 ----------

BY_RATIO = ["attachment", "happy", "wish", "sure", "think"]


@pytest.mark.parametrize("question,selected,expected", [
    ("Отсортируй эти же 5 слов по убыванию LogRatio.", (), BY_RATIO),
    ("У Джейн Остин отсортируй выбранные 5 слов из результата № 17 по убыванию LogRatio, сохрани их значения.",
     WORDS, BY_RATIO),
    ("Отсортируй по LogRatio", (), BY_RATIO),
    ("Отсортируй их по возрастанию LogRatio", (), BY_RATIO[::-1]),
    ("Отсортируй выбранные слова по LogRatio", ("think", "wish"), ["wish", "think"]),
    ("Sort these words by corpus count", (), ["think", "sure", "wish", "happy", "attachment"]),
    ("Отсортируй эти слова по частоте в корпусе", (), ["think", "sure", "wish", "happy", "attachment"]),
    ("Отсортируй их по алфавиту", (), sorted(WORDS)),
])
def test_sort_reorders_the_same_rows(question, selected, expected):
    turn = Turn.read(context(AUSTEN, WORDS, selected))
    plan = turn.resolve(question)
    assert [s.tool for s in plan.steps] == ["affinity_by_author"]
    result = affinity(plan)
    answer = render_evidence(plan, [result], question=question)
    table = [[c.strip() for c in line.strip("|").split("|")] for line in answer.splitlines() if line.startswith("|")][2:]
    assert [r[0] for r in table] == expected
    source = {r["word"]: r for r in ROWS}
    assert all([float(v) for v in r[1:]] == [float(v) for k, v in source[r[0]].items() if k != "word"] for r in table)
    assert rag_v2._review_render(answer, [result], plan.intent, None, {"deterministic": True})[0] == answer
    saved = turn.finish(plan, [result], False, answer=answer)["result"]
    assert saved["words"] == expected and saved["parent_id"] == "r17"
    word = saved["tables"][0]["columns"].index("word")
    assert [r[word] for r in saved["tables"][0]["rows"]] == expected
    # A sorted answer can be sorted again.
    assert Turn.read(context(saved["scope"], saved["words"])).resolve("Отсортируй по G²").steps
    assert result.data["top"] == ROWS


def test_sort_never_publishes_a_different_list():
    turn = Turn.read(context(AUSTEN, WORDS))
    plan = turn.resolve("Отсортируй эти слова по LogRatio")
    result = affinity(plan, ROWS[:4])
    assert "порядок не изменён" in render_evidence(plan, [result], question="Отсортируй")
    assert turn.finish(plan, [result], False) == {"version": 1, "result": None, "keep": True}


@pytest.mark.parametrize("scope,words,question", [
    ({}, WORDS, "Отсортируй эти слова по LogRatio"),
    (AUSTEN, WORDS, "Отсортируй эти слова"),
    ({}, [], "Отсортируй их по LogRatio"),
])
def test_unavailable_sort_explains_itself(scope, words, question):
    plan = Turn.read(context(scope, words)).resolve(question)
    assert plan.needs_clarify and plan.authoritative_clarify and not plan.steps


@pytest.mark.parametrize("question", [
    "Топ-10 фирменных слов Диккенса, отсортируй по LogRatio",
    "Отсортируй эти книги по скачиваниям",
    "Переведи эти слова",
])
def test_other_requests_are_not_sorted(question):
    plan = Turn.read(context(AUSTEN, WORDS)).resolve(question)
    assert plan is None or not plan.entities.raw_misc.get("_sort")


# ---------- WC-03 ----------

@pytest.mark.parametrize("name", ["Джейн Остин", "Austen"])
@pytest.mark.parametrize("metric", ["G²", "G2"])
def test_listing_metrics_does_not_change_the_plan(name, metric):
    short = fresh(f"Топ-5 фирменных слов {name}")
    full = fresh(f"Покажи топ-5 фирменных слов {name} по убыванию {metric} с числом вхождений "
                 "у автора и в корпусе, LogRatio и rel_freq.")
    assert full.intent == short.intent == "author_vocab"
    assert [(s.tool, s.args) for s in full.steps] == [(s.tool, s.args) for s in short.steps]


# ---------- WC-04 ----------

def test_refuted_explanations_leave_the_answer():
    answer = ("| Слово | Перевод |\n|---|---|\n| think | думать |\n\n"
              "* Перевод сгенерирован моделью, не словарём.\n\n"
              "Примеров нет. `example_sentence` удалён как LLM-сочинённый, вызовы не выполнялись.\n\n"
              "**Следующие шаги:**\n\n1. Запросить примеры.")
    out = annotate_answer(answer, CriticVerdict(
        verified=False, missing_caveats=[], summary="происхождение переводов выдумано",
        unsupported_claims=["Перевод сгенерирован моделью, не словарём — источник не указан",
                            "`example_sentence` удалён как LLM-сочинённый — поле просто пустое"]))
    assert "сгенерирован" not in out and "example_sentence" not in out and "Critic" not in out
    assert "| think | думать |" in out and "Примеров нет." in out and "1. Запросить примеры." in out
    assert "Часть пояснений убрана" in out


def test_claim_that_cannot_be_located_stays_visible():
    verdict = CriticVerdict(verified=False, missing_caveats=[], summary="s",
                            unsupported_claims=["слово встречается 4045 раз — нет в данных"])
    out = annotate_answer("| Слово | N |\n|---|---|\n| fog | слово встречается 4045 раз |", verdict)
    assert "⚠️" in out and out.count("4045") == 2


def test_critic_can_see_the_origin_of_a_translation(monkeypatch):
    from scripts.v2 import word_annotations
    from scripts.v2.critic import _build_payload_for_critic
    from scripts.v2.tool_registry import dispatch
    import scripts.v2.tools  # noqa: F401
    monkeypatch.setattr(word_annotations, "enrich_word", lambda **kw: {
        "word": "think", "translation_ru": "думать", "pos": "verb", "definition_en": "To use the mind.",
        "example_sentence": "invented"}, raising=False)
    r = dispatch("enrich_word", {"word": "think", "target_lang": "ru"})
    assert r.ok, r.error
    data = _build_payload_for_critic("a", [rag_v2._prompt_record(r)], "x", compact=False)["tool_results"][0]["data"]
    assert data["translation_source"] == "model" and data["example_sentence"] == ""
    assert "УДАЛЁН (LLM" not in r.data["_render_note"]
