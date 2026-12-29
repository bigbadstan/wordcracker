"""A dispatch is useful only if the resolved arguments match corpus evidence."""
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts import rag_tools
from scripts.v2.planner import entities, intent, plan


@pytest.mark.parametrize("question,word", [
    ("какие слова стоят рядом со sea у Melville", "sea"),
    ("Какие слова чаще всего встречаются рядом с «ocean» у Melville?", "ocean"),
    ("слова рядом со словом storm у Melville", "storm"),
])
def test_collocation_target_reaches_book_tokens(tmp_path, question, word):
    p = plan.build(intent.classify(question).label, entities.extract(question))
    step, = p.steps
    assert step.tool == "word_collocates" and step.args["word"] == word
    assert re.search(step.args["scope"]["author"], "Melville, Herman")
    tokens = tmp_path / "tokens.txt"
    tokens.write_text(f"whale\n{word}\nanchor\n", encoding="utf8")
    catalogue = pd.DataFrame([dict(author="Melville, Herman", language="en", id="PG1", downloads=1)])
    with patch.object(rag_tools, "_metadata_df", return_value=catalogue), \
            patch.object(rag_tools, "_tokens_path", return_value=tokens):
        result = rag_tools.word_collocates(**{k:v for k,v in step.args.items() if k != "metric"})
    assert result["total_occurrences"] == 1
    assert "anchor" in {r["word"] for r in result["top_collocates"]}


@pytest.mark.parametrize("label", ["similar_to", "author_closest", "author_influences"])
@pytest.mark.parametrize("name", ["Lovecraft, H. P. (Howard Phillips)", "Wells, H. G."])
def test_burrows_pivot_uses_literal_display_name(label, name):
    question = "посоветуй что-нибудь в стиле Lovecraft"
    assert intent.classify(question).label in ("similar_to", "author_closest")
    e = entities.Entities(author_regex="^" + name, top_n=1, raw_misc={"raw_text":question})
    step, = plan.build(label, e).steps
    assert step.tool == "author_influences"
    cache = dict(authors=[name, name.replace(".", "x"), "Poe, Edgar Allan"],
                 book_counts=[22, 50, 33], vectors=np.array([[1.,2.],[7.,8.],[1.,3.]]))
    with patch.object(rag_tools, "_burrows_load", return_value=cache):
        data = rag_tools.author_influences(**step.args)
    assert data["pivot_author"] == name
    assert data["top"][0]["author"] == "Poe, Edgar Allan"
