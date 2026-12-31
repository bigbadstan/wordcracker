"""An opening passage from a verified catalogue edition, never an upload."""
from scripts.v2._types import ToolResult
from scripts.v2.tool_registry import tool


@tool(name="book_opening", category="books", cost="cheap", cacheable=False,
      description="Read the beginning of one English Project Gutenberg edition or give word examples from it.",
      input_schema={"type": "object", "properties": {
          "pg_id": {"type": "string", "pattern": "^PG[1-9][0-9]{0,8}$"},
          "examples": {"type": "boolean"}}, "required": ["pg_id"]})
def book_opening(pg_id: str, examples: bool = False) -> ToolResult:
    from scripts.v2.book_text import book_opening as load

    result = load(pg_id)
    if not result.ok:
        return result
    data = dict(result.data)
    if examples:
        data.pop("opening", None)
        result.query["examples"] = True
    else:
        data.pop("examples", None)
    result.data = data
    return result


@tool(name="other_editions", category="books", cost="cheap", cacheable=False,
      description="List other catalogue editions of the same work by the same author.",
      input_schema={"type": "object", "properties": {
          "pg_id": {"type": "string", "pattern": "^PG[1-9][0-9]{0,8}$"}}, "required": ["pg_id"]})
def other_editions(pg_id: str) -> ToolResult:
    from scripts import rag_tools as rt
    from scripts.v2.book_text import book_meta
    from scripts.v2.tools._result_filters import _normalize_book_title

    meta = book_meta(pg_id)
    query = {"pg_id": pg_id}
    if not meta:
        return ToolResult.fail("other_editions", "not_found", "No verified English edition.", query=query)
    key = _normalize_book_title(meta["title"])
    frame = rt._metadata_df()
    rows = frame.loc[(frame["author"] == meta["author"]) & (frame["id"] != pg_id)]
    editions = []
    for candidate, title in rows[["id", "title"]].itertuples(index=False, name=None):
        if key and isinstance(title, str) and _normalize_book_title(title) == key:
            if entry := book_meta(candidate):
                editions.append(entry)
                if len(editions) == 10:
                    break
    return ToolResult.success("other_editions", {**meta, "editions": editions}, query=query)
