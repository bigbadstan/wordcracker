"""Exact tables for study words and translated lists.

One lexical step supplies the words and one annotation step per word supplies
its meaning. Joining them here keeps the row order, leaves a gap as a gap and
states the origin of the translation once, without a model paraphrasing it.
"""
from __future__ import annotations

from html import escape

from scripts.v2.template_executor import md_table


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        return "—"
    text = escape(" ".join(value.split()), quote=False)
    for ch in "\\*_`[]|":
        text = text.replace(ch, "\\" + ch)
    return text


def _parts(plan, results):
    """(source, words, annotations), or None for an unrelated or partial plan."""
    if plan.intent not in ("learning", "translate_word_list") or not results:
        return None
    annotated = [r for r in results if r.tool == "enrich_word"]
    if not annotated:
        return None
    source = None
    if plan.intent == "learning":
        source = results[0]
        if (source.tool != "learning_words" or not source.ok or not isinstance(source.data, dict)
                or len(annotated) != len(results) - 1):
            return None
        planned = sum(s.tool == "enrich_word" for s in plan.steps)
        words = [r["word"] for r in source.data.get("results", [])][:planned]
    else:
        if len(annotated) != len(results):
            return None
        words = [s.args["word"] for s in plan.steps]
    if not words or len(set(words)) != len(words):
        return None
    return source, words, {r.query.get("word"): r.data for r in annotated if r.ok and isinstance(r.data, dict)}


def word_table(plan, results) -> dict | None:
    parts = _parts(plan, results)
    if parts is None:
        return None
    source, words, data = parts
    counts = {r["word"]: r for r in source.data["results"]} if source else {}
    columns = ["word", "pos", "translation_ru", "definition_en"] + (["scope_count", "corpus_count"] if source else [])
    rows = []
    for w in words:
        d = data.get(w, {})
        rows.append([w, *(d.get(k) or None for k in ("pos", "translation_ru", "definition_en")),
                     *((counts[w].get("scope_count"), counts[w].get("corpus_count")) if source else ())])
    return {"tool": "learning_words" if source else "enrich_word", "columns": columns, "rows": rows,
            "col_meta": {"word": {"kind": "word"}}}


def _selection(plan, source, shown, ru) -> list[str]:
    e, d = plan.entities, source.data
    where = _text(e.book_title or e.book_id or "")
    if e.book_title and e.book_id:
        where += f" · {e.book_id}"
    lines = ["### " + where] if where != "—" else []
    requested = e.top_n or shown
    if shown < requested:
        lines.append(f"Показано слов — {shown} из {requested}." if ru else f"Showing {shown} of {requested} words.")
    band = d.get("band") or {}
    low, high = band.get("min_corpus"), band.get("max_corpus")
    if type(low) is int and type(high) is int:
        level = e.cefr
        lines.append(
            (f"Запрошен уровень {level}. " if level else "") +
            f"Слова отобраны по частоте. Каждое встречается в корпусе от {low} до {high} раз "
            f"и заметно чаще обычного {'в этой книге' if e.book_id else 'в выбранных текстах'}. Уровень CEFR отдельных слов не проверялся." if ru else
            (f"Requested level {level}. " if level else "") +
            f"Words are selected by frequency. Each occurs {low} to {high} times in the corpus "
            f"and is unusually frequent in {'this book' if e.book_id else 'the selected texts'}. The CEFR level of individual words was not checked.")
    return lines


def _untranslated(plan, source, ru):
    rows = source.data["results"]
    if not rows:
        return None
    return "\n\n".join([
        *_selection(plan, source, len(rows), ru),
        md_table(["Слово", "В книге", "В корпусе"] if ru else ["Word", "In book", "In corpus"],
                 [[_text(r["word"]), str(r["scope_count"]), str(r["corpus_count"])] for r in rows]),
    ])


def render_words(plan, results, ru: bool) -> str | None:
    e = plan.entities
    if (e.exclude_archaic or (e.raw_misc or {}).get("_translate_to")) and plan.intent == "learning":
        return None  # These requests carry extra disclosures of their own.
    if (plan.intent == "learning" and e.book_id and [r.tool for r in results] == ["learning_words"]
            and results[0].ok):
        return _untranslated(plan, results[0], ru)
    parts = _parts(plan, results)
    if parts is None:
        return None
    source, words, data = parts
    names, missing, rows = [], [], []
    for w in words:
        d = data.get(w)
        if d is None:
            missing.append(w)
            d = {}
        translation = _text(d.get("translation_ru"))
        if d.get("propn_gate"):
            names.append(w)
            translation = "имя собственное" if ru else "proper name"
        rows.append([_text(w), _text(d.get("pos")), translation, _text(d.get("definition_en"))])
    sections = _selection(plan, source, len(words), ru) if source else []
    sections.append(md_table(
        ["Слово", "Часть речи", "Перевод", "Определение"] if ru else
        ["Word", "Part of speech", "Russian", "Definition"], rows))
    if len(missing) < len(words):
        sections.append("Перевод, часть речи и определение предложила модель. По словарю они не проверены." if ru else
                        "The model suggested the translation, part of speech and definition. "
                        "They were not checked against a dictionary.")
    if missing:
        listed = ", ".join(map(_text, missing))
        sections.append(f"Не удалось получить перевод — {listed}." if ru else f"No translation available for {listed}.")
    total = (e.raw_misc or {}).get("_prior_words_total") or len(words)
    if not source and total > len(words):
        sections.append(f"Показаны первые {len(words)} слов из {total}." if ru else
                        f"Showing the first {len(words)} of {total} words.")
    return "\n\n".join(sections)
