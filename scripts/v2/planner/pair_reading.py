"""Reading questions about two authors bound to a selected comparison."""
from __future__ import annotations

import re

from .builders._common import PlanStep, QueryPlan
from .entities import AUTHOR_ALIASES, Entities, _LEVEL_RE, normalize_cefr


_POOL = 3
_READING = re.compile(
    r"\b(?:легче|проще|полегче|попроще|сложнее|труднее|тяжелее|лёгкие|легкие|простые|"
    r"читать|почитать|читается|читаются|чтени[яею]|читабельност[ьи]|сложност[ьи]|"
    r"книг[ауие]?|произведения|подойд[её]т|подойдут|осилю|с (?:кого|чего) (?:бы )?(?:лучше )?начать|"
    r"easier|easiest|simpler|harder|more difficult|read|reading|readable|readability|"
    r"difficulty|books?|cefr|flesch|start with)\b", re.I)
# Match the complete request after removing the two known names, levels and
# quantities. A third name, book, genre, language or topic must survive and
# prevent a stale comparison from claiming the question.
_WORDS = frozenset("""
    а и или давай теперь еще ещё только покажи дай подбери предложи посоветуй порекомендуй
    пожалуйста можно есть мне меня на с со в для если у из от за к их них им оба обе обоих
    обоим каждого каждому каждый автор автора авторов авторам писатель писателя писателей
    кто кого кому что чего какой какая какие какую каков чей чьи первых первые
    как я лучше начать начинать стоит больше доступнее всё все указанием пишет пишут
    язык текст тексты читать ли бы ты ну тогда всё-таки посоветуешь посоветовал посоветовала
    укажи сравни сравнить подходит уровни уровне уровней уровень уровня уровнями
    уровнем уровню языка английского английском языке мой моего моём моем по-английски
    пример примеры примера примеров двоих
    language prose writing you could tell
    who whom which what whose is are would should can do does i my me for with at in of
    if it am have be examples example
    a an and or vs versus the to this these those their them both all now only
    each per by please show give suggest recommend compare about how include indicate
    from author authors writer writers levels level english texts
    most more less difficult best better start first
""".split())
_NUMBER = re.compile(
    r"\b(?:(по) )?(\d{1,3}|один|одну|одной|одна|два|две|пару|паре|три|"
    r"one|two|three|couple|pair)\b")
_NUMBERS = dict.fromkeys("один одну одной одна one".split(), 1)
_NUMBERS.update(dict.fromkeys("два две пару паре two couple pair".split(), 2))
_NUMBERS.update({"три": 3, "three": 3})
_EACH = re.compile(r"\b(?:каждого|каждому|каждый|each|per)\b")
_ORDINAL = re.compile(
    r"\b(перв(?:ого|ому|ый|ой)|втор(?:ого|ому|ой)|[12]-(?:го|й)|"
    r"(?:first|second)(?: (?:one|author|writer))?)(?! (?:books?|книг\w*|\d|two|three)\b)\b")


def _spellings(name: str):
    """Literal names in either order and the same curated aliases as extract()."""
    surname, _, rest = name.partition(", ")
    yield name
    if surname:
        yield surname
    if rest:
        for part in re.split(r"[()]", rest):
            if part.strip():
                yield part.strip() + " " + surname
    for text, selector in AUTHOR_ALIASES.items():
        if selector in ("^" + surname + ",", "^" + name, "^" + name + "$"):
            yield text
    if name == "Poe, Edgar Allan":
        yield from ("эдгар по", "эдгара по", "эдгар аллан по", "эдгара аллана по")
    elif name == "Lovecraft, H. P. (Howard Phillips)":
        yield from ("говард лавкрафт", "говарда лавкрафта",
                    "говард филлипс лавкрафт", "говарда филлипса лавкрафта")


def _subjects(text, names):
    """Return residual text and the explicitly selected side(s), if any."""
    selected = set()

    def ordinal(m):
        # "Who should I read first?" uses 'first' as an adverb.
        if m[1] == "first" and not text[:m.start()].endswith("the "):
            return m[1]
        selected.add(0 if m[1].startswith(("перв", "1", "first")) else 1)
        return " "

    text = _ORDINAL.sub(ordinal, text)
    labels = {}
    for i, name in enumerate(names):
        for label in _spellings(name):
            labels.setdefault(label.casefold(), set()).add(i)
    for label in sorted(labels, key=len, reverse=True):
        pattern = re.escape(label)
        if label == "по":
            # «по 2», «по паре», «по уровню» are prepositions even if
            # Edgar Allan Poe is one of the two selected authors.
            pattern = (r"(?:(?<=\bу )по|(?<=\bот )по|по(?!-|\s+(?:\d+|одн\w*|две|два|три|пар\w*|"
                       r"книг\w*|уров\w*|сложности|чтению|читабельности|cefr|flesch)\b))")
        elif re.search("[а-яё]$", label):
            pattern += r"(?:а|я|у|ю|е|ом|ем|ь|ого|ому|ий|ой)?"
        text, hits = re.subn(r"(?<!\w)" + pattern + r"(?!\w)(?:'s)?", " ", text)
        if hits:
            if len(labels[label]) != 1:
                return None, None
            selected.update(labels[label])
    return " ".join(text.split()), selected


def _clarify(question):
    return QueryPlan(
        "clarify", Entities(), [], needs_clarify=True, authoritative_clarify=True,
        clarify_question=("Укажите один уровень и от одной до трёх книг на автора."
                          if re.search("[а-яё]", question, re.I) else
                          "Please specify one level and one to three books per author."))


def _resolve(question: str, scope: dict, *, direct: bool) -> QueryPlan | None:
    from .research import _literal_selector, _rank_name

    names = scope.get("authors")
    count, level = scope.get("top_n"), scope.get("cefr")
    if not scope.get("reading") and (scope.get("pos_filter") or type(count) is int and count > _POOL):
        count = None  # a vocabulary table's row limit cannot constrain a new reading list
    if (not isinstance(names, list) or len(names) != 2 or not all(_rank_name(n) and n.strip() == n for n in names)
            or names[0].casefold() == names[1].casefold()
            or count is not None and (type(count) is not int or not 1 <= count <= _POOL)
            or level is not None and (not isinstance(level, str) or not _LEVEL_RE.fullmatch(level))):
        return None
    q = " ".join(normalize_cefr(question).casefold().replace("’", "'").split())
    q = re.sub(r"\b(who|what|which)'s\b", r"\1 is", q)
    q = re.sub(r"\bi'm\b", "i am", q)
    q = re.sub(r"\bwhich (?:one|of the two)\b", "which", q)
    q = re.sub(r"\b(?:кто|кого) из двух авторов\b", "кто", q)
    q, selected = _subjects(q, names)
    if q is None or (direct and len(selected) != 2):
        return None
    q = " ".join(re.sub(r"[,.:;?!–—]", " ", q).split())
    levels = {code.upper() for code in _LEVEL_RE.findall(q)}
    q = _LEVEL_RE.sub(" ", q)
    numbers = list(_NUMBER.finditer(q))
    single = len(selected) == 1
    reading = _READING.search(q)
    per_book = re.search(r"\bпо книге\b", q)
    quantity_edit = numbers and (scope.get("reading") or numbers[0][1] or _EACH.search(q))
    if not (reading or levels or not direct and (single or quantity_edit)):
        return None
    # A standalone «По» can be a newly named author. Consume only a
    # grammatical preposition here, after amounts such as «по две».
    residue = re.sub(r"\bпо (?=книге\b|уровню\b|сложности\b|cefr\b|flesch\b)", "", _NUMBER.sub(" ", q))
    if not set(_READING.sub(" ", residue).split()) <= _WORDS:
        return None
    if len(levels) > 1 or len(numbers) > 1:
        return _clarify(question)
    if levels:
        level = levels.pop()
    if numbers:
        match, = numbers
        count = int(match[2]) if match[2].isdigit() else _NUMBERS[match[2]]
        if not single and not match[1] and not _EACH.search(q):
            # A couple of books is one for each author. Do not silently
            # invent an uneven distribution for an odd total.
            if count % 2:
                return _clarify(question)
            count //= 2
        if not 1 <= count <= _POOL:
            return _clarify(question)
    elif per_book:
        count = 1
    e = Entities(lang_hint="en", cefr=level, top_n=count)
    if single:
        from .builders.learning import _plan_learning_books
        e.author_regex = _literal_selector(names[selected.pop()]) + "$"
        return _plan_learning_books(e)

    e.raw_misc["author_pair"] = list(names)
    steps = [PlanStep("top_books_by_downloads", dict(
        top=_POOL, lang="en", author_regex=_literal_selector(name) + "$", for_reading=True))
        for name in names]
    steps.extend(PlanStep("book_readability", {}, depends_on=[pool],
                          inject_result_as=f"pg_id@{rank}", optional=True)
                 for pool in range(2) for rank in range(_POOL))
    return QueryPlan("book_readability_compare", e, steps, expected_cost="heavy",
                     explain="Compare measured readability of up to three available books per author.")


def pair_plan(question: str, scope: dict) -> QueryPlan | None:
    if not isinstance(scope, dict) or scope.get("intent") != "author_compare":
        return None
    return _resolve(question, scope, direct=False)


def may_compare_reading(question: str) -> bool:
    return bool(_READING.search(question) or _LEVEL_RE.search(normalize_cefr(question)))


def direct_pair_plan(question: str, entities: Entities) -> QueryPlan | None:
    """Only a direct, explicit reading request with two resolved authors."""
    if (not entities.author_regex or len(entities.multi_author_regex) != 1
            or entities.book_id or entities.book_title or entities.multi_book_titles
            or entities.multi_book_ids or entities.year_from or entities.year_to
            or not may_compare_reading(question)):
        return None
    from .research import canonical_pair
    return _resolve(question, {"authors": canonical_pair(entities)}, direct=True)
