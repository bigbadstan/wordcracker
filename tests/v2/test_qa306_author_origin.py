"""QA 3.0.6 (2027-01-01), WC-06. A requested country is applied or questioned, never dropped."""
import pytest

from scripts.v2.planner.entities import extract
from scripts.v2.planner.intent import classify
from scripts.v2.planner.plan import build
from scripts.v2.planner.research import Turn

TAIL = " на английском языке по числу скачиваний"


def plan(question):
    return build(classify(question).label, extract(question))


@pytest.mark.parametrize("who,country", [
    ("российских авторов", "RU"), ("русских авторов", "RU"), ("авторов из России", "RU"),
    ("российских писателей", "RU"), ("писателей России", "RU"), ("современных российских авторов", "RU"),
    ("авторов из Франции", "FR"), ("авторов из Германии", "DE"), ("авторов из Англии", "GB"),
    ("авторов из США", "US"), ("польских авторов", "PL"), ("ирландских писателей", "IE"),
])
def test_ranking_keeps_the_author_country(who, country):
    step, = plan(f"Топ-5 книг {who}{TAIL}").steps
    assert step.tool == "top_books_by_country"
    assert {k: step.args[k] for k in ("country", "lang", "top")} == {"country": country, "lang": "en", "top": 5}


@pytest.mark.parametrize("question,country", [
    ("Top 5 books by Irish authors by downloads", "IE"),
    ("Top 5 books by authors from Poland by downloads", "PL"),
    ("Посоветуй книги российских авторов для B1", "RU"),
])
def test_other_rankings(question, country):
    assert plan(question).steps[0].args["country"] == country


@pytest.mark.parametrize("question", [
    "Топ-5 книг" + TAIL,
    "Посоветуй книги авторов из этого списка",
])
def test_no_country_keeps_the_general_ranking(question):
    assert plan(question).steps[0].tool == "top_books_by_downloads"


@pytest.mark.parametrize("question", [
    "Дай 5 полезных слов из книги Dracula с переводом на русский", "Книги о России", "Топ-5 книг про Россию",
])
def test_translation_target_and_topic_are_not_an_origin(question):
    assert extract(question).country is None


@pytest.mark.parametrize("who", [
    "шотландских авторов", "авторов из Лондона", "авторов из Северной Ирландии", "кроме русских авторов",
    "русских и французских авторов", "авторов не из России",
])
def test_unsupported_origin_is_questioned(who):
    p = plan(f"Топ-5 книг {who}{TAIL}")
    assert p.needs_clarify and p.authoritative_clarify and not p.steps
    assert who in p.clarify_question


@pytest.mark.parametrize("question,countries", [
    ("Сравни русских и американских авторов", ["RU", "US"]),
    ("Сравни российских и американских авторов", ["RU", "US"]),
    ("Сравни американских и русских авторов", ["US", "RU"]),
    ("Сравни британских и американских авторов", ["GB", "US"]),
])
def test_comparison_uses_the_requested_countries(question, countries):
    p = plan(question)
    assert [s.args["country"] for s in p.steps] == countries
    assert countries[0] in p.render_notes[0] and countries[1] in p.render_notes[0]


@pytest.mark.parametrize("question,country", [
    ("А теперь только российских", "RU"), ("А теперь только ирландских", "IE"),
    ("А теперь только немецких", "DE"), ("Нет, именно книги ирландских авторов", "IE"),
    ("Нет, именно книги авторов из России", "RU"),
])
def test_dialogue_edit_changes_only_the_country(question, country):
    p = Turn.read({"version": 1, "source": {"id": "a", "words": [], "scope": {
        "intent": "learning_books", "country": "GB", "cefr": "B1", "level": "intermediate"}}}).resolve(question)
    assert p.entities.country == country and p.entities.cefr == "B1"
    assert p.steps[0].args["country"] == country
