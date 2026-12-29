"""Synthetic records isolate which edition and which metric support a number."""
import pytest

from scripts.v2 import critic, numeric_audit as audit, rag_v2
from scripts.v2._types import ToolResult


BOOKS = {"top": [{"id": "PG101", "title": "North", "downloads": 312},
                 {"id": "PG102", "title": "South", "downloads": 321}]}


def test_self_description_is_not_an_undated_index_report():
    intro = rag_v2._intro_text()
    assert "Gutenberg" in intro
    assert "55 тыс" not in intro and "Никаких agentic-loop" not in intro
    assert len(intro) < 800


@pytest.mark.parametrize("key,first,second", [
    ("PG ID", "PG101", "PG102"), ("Название", "North", "South"),
])
def test_repair_swapped_downloads_by_row_not_position(key, first, second):
    answer = (f"| {key} | Скачивания |\n|---|---|\n"
              f"| {second} | 312 |\n| {first} | 321 |\n")
    report = audit.audit_numbers(answer, [{"data": BOOKS}])
    assert len(report.mismatches) == 2
    repaired = audit.repair_with_audit(answer, report)
    assert f"| {second} | 321 |" in repaired
    assert f"| {first} | 312 |" in repaired
    assert not audit.audit_numbers(repaired.split("---\n\n🔧")[0], [{"data": BOOKS}]).has_issues()


def test_only_explicit_statistic_is_repaired():
    answer = "| Word | By author | In corpus | Share |\n|---|---|---|---|\n| sky | 98 | 12 | 33% |"
    rows = [{"word": "sky", "author_count": 12, "corpus_count": 98}]
    report = audit.audit_numbers(answer, [{"data": {"top": rows}}])
    assert "| sky | 12 | 98 | 33% |" in audit.repair_with_audit(answer, report)


def test_ambiguous_title_cannot_supply_a_replacement():
    records = [{"data": BOOKS}, {"data": {"top": [{"title": "North", "downloads": 222}]}}]
    answer = "| Title | Downloads |\n|---|---|\n| North | 222 |"
    assert audit.repair_with_audit(answer, audit.audit_numbers(answer, records)) == answer


def test_number_fabrication_overrides_positive_critic(monkeypatch):
    monkeypatch.setattr(critic, "review", lambda *a, **kw: critic.CriticVerdict(True, [], [], "ok"))
    result = ToolResult.success("top_books_by_downloads", BOOKS)
    answer, verdict, report, *_ = rag_v2._review_render(
        "У книги 7000 скачиваний.", [result], "book_extremum", "unused", {})
    assert report.has_issues()
    assert verdict.public_verified is not True
    assert "У книги 7000" not in answer


def test_scoped_prose_does_not_borrow_digits_from_other_edition():
    answer = "PG102 — 321 скачивание. PG101 — 321 скачивание."
    report = audit.audit_numbers(answer, [{"data": BOOKS}])
    repaired = audit.repair_with_audit(answer, report)
    assert "PG102 — 321 скачивание. PG101 — 312 скачивание." in repaired


def test_several_returned_counts_are_not_interchangeable():
    records = [{"data": {"top_requested": 25, "top_returned": n}} for n in [12, 18]]
    report = audit.audit_numbers("Показываю 17 слов.", records)
    assert report.has_issues() and report.mismatches[0].repair_value is None
