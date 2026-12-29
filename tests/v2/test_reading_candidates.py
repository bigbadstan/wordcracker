from scripts.v2.tools.books import top_books


def test_sample_replaces_missing_files_gutenberg_index_and_repeat_editions(tmp_path, monkeypatch):
    monkeypatch.setattr(top_books, "_TEXTS", tmp_path)
    for idx in (1, 2, 3, 4, 6):
        (tmp_path / f"pg{idx}.txt").write_text("A text.")
    rows = [dict(id=f"PG{i}", title=title, author="Author", downloads=100-i) for i, title in enumerate([
        "The Adventures of Holmes", "Adventures of Holmes: Illustrated",
        "Index of the Project Gutenberg Works of Author", "A Study in Scarlet",
        "Missing", "The Lost World"], 1)]
    def ranked(top, **filters):
        return {"top": rows[:top], "top_n": top, **filters}
    monkeypatch.setattr("scripts.rag_tools.top_books_by_downloads", ranked)
    regular = top_books.top_books_by_downloads(top=3)
    assert [r["id"] for r in regular.data["top"]] == ["PG1", "PG2", "PG3"]
    reading = top_books.top_books_by_downloads(top=3, for_reading=True)
    assert [r["id"] for r in reading.data["top"]] == ["PG1", "PG4", "PG6"]
    assert reading.data["top_n"] == reading.query["top"] == 3 and reading.query["for_reading"]
    assert top_books._reading_candidates([dict(rows[0], id="../PG1"), dict(rows[0], id="U1")], 2) == []
