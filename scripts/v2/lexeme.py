"""Supported Latin word forms. Keep web/public/notebook.js in sync."""
import re

# Corpus spellings include ligatures (anæmic) and accented loanwords.
_LATIN = r"A-Za-zÀ-ÖØ-öø-ÿŒœŸ"
WORD = re.compile(rf"[{_LATIN}]+(?:['’-][{_LATIN}]+)*")
