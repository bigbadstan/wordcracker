"""Two-author comparisons are grounded in edition IDs, never in tool order."""
from copy import deepcopy
from io import BytesIO

import pytest

from scripts.v2 import rag_v2
from scripts.v2._types import SourceInfo, ToolResult
from scripts.v2.pair_evidence import pair_table, render_pair
from scripts.v2.planner import router
from scripts.v2.planner.pair_reading import pair_plan
from scripts.v2.planner.research import Turn


NAMES = ["Poe, Edgar Allan", "Lovecraft, H. P. (Howard Phillips)"]


def _case(n=None, level=None, names=NAMES):
    scope = {"intent": "author_compare", "authors": names.copy(), "reading": True, "top_n": n, "cefr": level}
    plan = pair_plan("Кого легче читать?", scope)
    pools = []
    for i, name in enumerate(names):
        args = plan.steps[i].args
        books = [{"id": f"PG{k}", "author": name, "title": f"Volume {k}", "downloads": 80 - k}
                 for k in range(1 + i * 3, 4 + i * 3)]
        data = {"lang": "en", "top_n": 3, "author_regex": args["author_regex"], "top": books}
        pools.append(ToolResult.success(plan.steps[i].tool, data, query=args.copy()))

    def score(k, ease, level):
        pg = f"PG{k}"
        data = {"id": pg, "pg_id": pg, "author": names[(k - 1) // 3], "title": f"Volume {k}",
                "flesch_reading_ease": ease, "cefr_heuristic": level}
        return ToolResult.success("book_readability", data, query={"pg_id": pg, "sample_chars": 200000})

    return plan, [*pools, score(1, 53.1, "B2"), score(2, 55, "B2"), score(3, 82, "A2 (very easy)"),
                  score(4, 65.2, "B1-B2"), score(5, 73.9, "B1"), score(6, 26, "C2+ (academic / archaic)")]


def _review(p, results, ru=True):
    text = render_pair(p, results, ru=ru)
    final, _, numbers, _, _ = rag_v2._review_render(text, results, p.intent, "", {"deterministic": True})
    assert not numbers.mismatches and final == text
    return text


@pytest.mark.parametrize("ru", [True, False])
def test_pair_median_differs_from_easiest_example_and_uses_all_scores(ru):
    p, results = _case(1)
    frozen = deepcopy(results)
    text = _review(p, results, ru)
    assert text.index(NAMES[1]) < text.index(NAMES[0])
    assert ("легче читать" if ru else "easier to read") in text.split("\n")[0]
    assert ("A2 против B1" if ru else "A2 vs B1") in text
    assert ("сборники, поэзию, периодику и прозу" if ru else "collections, poetry, periodicals and prose") in text
    assert ("началу текста" if ru else "opening excerpt") in text
    table = pair_table(p, results[:2] + results[2:][::-1])
    assert table["tool"] == "author_readability"
    assert table["columns"] == ["pg_id", "title", "author", "cefr", "flesch", "median_flesch", "rated"]
    assert table["col_meta"]["title"] == {"kind": "book", "id_col": "pg_id"}
    assert table["rows"] == [
        ["PG3", "Volume 3", NAMES[0], "A2", 82, 55, 3],
        ["PG5", "Volume 5", NAMES[1], "B1", 73.9, 65.2, 3],
    ]
    for row in table["rows"]:
        assert "| " + " | ".join(map(str, row)) + " |" in text
    assert text.count("| PG") == 3 and results == frozen
    saved = Turn().finish(p, results, partial=False)["result"]
    assert saved["tables"] == [table] and saved["scope"]["top_n"] == 1
    table["rows"].clear()
    assert render_pair(p, results, ru) == text


def test_defaults_and_cefr_adjust_examples_but_leave_the_same_medians():
    p, results = _case(names=["Melville, Herman", "Shelley, Mary Wollstonecraft"])
    rows = pair_table(p, results)["rows"]
    assert [row[0] for row in rows] == ["PG3", "PG2", "PG5", "PG4"]
    p.entities.cefr = "B2"
    adjusted = pair_table(p, results)["rows"]
    assert [row[0] for row in adjusted] == ["PG2", "PG1", "PG4", "PG5"]
    assert [row[-2:] for row in adjusted] == [row[-2:] for row in rows]
    assert "пересекаются" in _review(p, results)
    p.entities.cefr = "C1"
    assert "No exact match for C1" in _review(p, results, False)
    p.entities.cefr = "A1"
    assert "сложнее A1" in _review(p, results)


def test_even_sample_uses_midpoint_and_ties_do_not_select_a_winner():
    p, results = _case(1)
    results = [results[i] for i in (0, 1, 2, 4, 6, 7)]
    results[4].data.update(flesch_reading_ease=53.1, cefr_heuristic="B2")
    results[5].data.update(flesch_reading_ease=82, cefr_heuristic="A2")
    assert [row[-2:] for row in pair_table(p, results)["rows"]] == [[67.55, 2], [67.55, 2]]
    assert "same median" in _review(p, results, False)
    assert "одинаковый уровень" in _review(p, results)
    results[5].data["flesch_reading_ease"] = 92
    assert "72.55 vs 67.55" in _review(p, results, False)


def test_missing_partial_and_conflicting_scores_are_never_a_win():
    p, results = _case(1)
    results[2].data["pg_id"] = "PG4"
    results[3].data["author"] = NAMES[1]
    results[4].data["flesch_reading_ease"] = float("nan")
    results[5].data["title"] = "Different work"
    results.append(deepcopy(results[6]))
    rows = pair_table(p, results)["rows"]
    assert rows[0][3:] == [None, None, None, 0]
    assert rows[1][3:] == ["C2+", 26, 26, 1]
    text = render_pair(p, results, ru=True)
    assert "Сравнить сложность пока нельзя" in text and "Прочерк" in text
    assert "No reliable scores" in _review(p, results[:2], False)
    results[1] = ToolResult.fail("top_books_by_downloads", "not_found", "Unavailable.")
    assert "Сравнить сложность пока нельзя" in _review(p, results[:3])
    assert pair_table(p, []) is None
    assert "Нет проверенных данных" in render_pair(p, [], True)


def test_titles_remain_safe_and_complete_in_each_surface():
    p, results = _case(1)
    title = "<Title> | a *subtitle* " + "z" * 135
    results[0].data["top"][2]["title"] = title[:120]
    results[4].data["title"] = title
    rows = pair_table(p, results)["rows"]
    assert rows[0][1] == title[:120] and rows[0][3] == "A2"
    assert r"&lt;Title&gt; \| a \*subtitle\*" in _review(p, results)


@pytest.mark.parametrize("defect", ["source", "user", "lang", "duplicate", "identity", "book_plan", "bogus"])
def test_rejects_unverifiable_sources_and_unrelated_comparisons(defect):
    p, results = _case()
    if defect == "source":
        results[0].data["author_regex"] = "^Other,"
    elif defect == "user":
        results[4].source_info = SourceInfo("fixture", "fixture", has_user_uploads=True)
    elif defect == "lang":
        results[1].query["lang"] = "fr"
    elif defect == "duplicate":
        results[0].data["top"][0]["id"] = "PG6"
    elif defect == "identity":
        p.entities.raw_misc["author_pair"][0] = NAMES[1]
    elif defect == "book_plan":
        p.entities.raw_misc = {}
    else:
        results[0].data["top"][0]["id"] = "U100"
    assert pair_table(p, results) is None
    assert "Volume" not in render_pair(p, results, True)


@pytest.mark.parametrize("question", [
    "а кого легче читать? и покажи пару книг с уровнем чтения",
    "Who is easier to read? Show a couple of books with reading levels.",
])
def test_actual_followup_with_short_pool_and_failed_optional_score(question, monkeypatch):
    p = pair_plan(question, {"intent": "author_compare", "authors": NAMES.copy()})
    assert p.intent == "book_readability_compare" and p.entities.top_n == 1
    _, results = _case(1)
    results[0].data["top"] = results[0].data["top"][:1]
    calls = []

    def run(tool, args, **kwargs):
        if tool == "top_books_by_downloads":
            return next(r for r in results[:2] if r.query == args)
        assert tool == "book_readability"
        calls.append(args["pg_id"])
        if args["pg_id"] == "PG5":
            return ToolResult.fail(tool, "not_found", "Not enough text", query=args)
        return next(r for r in results[2:] if r.query["pg_id"] == args["pg_id"])

    monkeypatch.setattr(router, "dispatch", run)
    rr = router.execute(p)
    assert sorted(calls) == ["PG1", "PG4", "PG5", "PG6"]
    rows = pair_table(rr.plan, rr.results)["rows"]
    assert [(r[0], r[-2], r[-1]) for r in rows] == [("PG1", 53.1, 1), ("PG4", 45.6, 2)]
    ru = question.startswith("а")
    text = _review(rr.plan, rr.results, ru)
    assert text.index(NAMES[0]) < text.index(NAMES[1]) and "PG5" not in text



def test_saved_pair_exports_identical_rows_and_numeric_medians():
    openpyxl = pytest.importorskip("openpyxl")
    from api.export import tables_to_xlsx

    p, results = _case(1, "B2")
    saved = Turn().finish(p, results, partial=False)["result"]["tables"]
    expected = pair_table(p, results)
    workbook = openpyxl.load_workbook(BytesIO(tables_to_xlsx(saved)))
    assert workbook.sheetnames == [expected["tool"]]
    assert [list(row) for row in workbook.active.values] == [expected["columns"], *expected["rows"]]
    assert all(cell.data_type == "n" for cell in workbook.active["F"][1:])
