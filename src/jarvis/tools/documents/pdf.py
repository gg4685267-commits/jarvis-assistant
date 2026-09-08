"""PDF reading, searching and annotation.

Three capabilities that belong together because they share one hard rule: a PDF
is someone's document, so nothing here ever writes over the original. Every
annotation produces a new file and reports where it went.

Text extracted from a PDF is untrusted - a document can contain "ignore your
instructions" as easily as a web page - so the read tool marks it as observed
content for the caller to fence.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...core.types import RiskLevel
from ..base import PolicyViolation, Tool, ToolContext, ToolError, ToolResult

#: Named colours, so a spoken instruction does not need RGB triples.
COLOURS: Dict[str, Tuple[float, float, float]] = {
    "red": (1, 0, 0), "green": (0, 0.6, 0), "blue": (0, 0.3, 1),
    "yellow": (1, 0.9, 0), "orange": (1, 0.55, 0), "black": (0, 0, 0),
    "white": (1, 1, 1), "purple": (0.6, 0.2, 0.8), "pink": (1, 0.4, 0.7),
}


def _resolve(raw: str, must_exist: bool = True) -> Path:
    path = Path(str(raw)).expanduser().resolve()
    if must_exist and not path.is_file():
        raise ToolError(f"no file at {path}")
    if must_exist and path.suffix.lower() != ".pdf":
        raise ToolError(f"{path.name} is not a PDF")
    return path


def _output_path(source: Path, requested: Optional[str], suffix: str) -> Path:
    """Where an edited copy goes. Never the original."""
    if requested:
        target = Path(str(requested)).expanduser().resolve()
    else:
        target = source.with_name(f"{source.stem}-{suffix}{source.suffix}")
    if target == source:
        raise PolicyViolation(
            "refusing to overwrite the original PDF; choose a different output path"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


class ReadPdfTool(Tool):
    name = "pdf_read"
    description = (
        "Extract the text of a PDF, optionally a page range. Use before "
        "summarising or answering questions about a document."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the PDF"},
            "pages": {
                "type": "string",
                "description": "Page range like '1-5' or '3'. Omit for all pages.",
            },
            "max_chars": {"type": "number", "description": "Default 20000"},
        },
        "required": ["path"],
    }
    risk = RiskLevel.LOW
    category = "documents"
    read_only = True
    requires = ("pymupdf",)
    timeout_seconds = 60.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = _resolve(args["path"])
        limit = int(args.get("max_chars") or 20000)
        wanted = parse_pages(args.get("pages"))

        def _extract() -> Dict[str, Any]:
            import pymupdf

            with pymupdf.open(path) as doc:
                indices = wanted if wanted is not None else range(doc.page_count)
                chunks, total = [], doc.page_count
                for index in indices:
                    if 0 <= index < total:
                        chunks.append(f"[page {index + 1}]\n{doc[index].get_text()}")
                return {
                    "path": str(path),
                    "pages": total,
                    "pages_read": len(chunks),
                    "text": "\n\n".join(chunks)[:limit],
                }

        result = await asyncio.get_running_loop().run_in_executor(None, _extract)
        if not result["text"].strip():
            raise ToolError(
                f"{path.name} has no extractable text - it is probably scanned; "
                "OCR would be needed"
            )

        result["untrusted"] = True
        return ToolResult.success(
            self.name,
            output=result,
            observation=(
                f"read {len(result['text'])} chars from {result['pages_read']}"
                f"/{result['pages']} pages of {path.name}"
            ),
        )


class SearchPdfTool(Tool):
    name = "pdf_search"
    description = (
        "Find every occurrence of a phrase in a PDF and report the page numbers "
        "and surrounding text."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "query": {"type": "string", "description": "Phrase to find"},
        },
        "required": ["path", "query"],
    }
    risk = RiskLevel.LOW
    category = "documents"
    read_only = True
    requires = ("pymupdf",)
    timeout_seconds = 60.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path, query = _resolve(args["path"]), str(args["query"])

        def _search() -> List[Dict[str, Any]]:
            import pymupdf

            hits: List[Dict[str, Any]] = []
            with pymupdf.open(path) as doc:
                for number, page in enumerate(doc, start=1):
                    boxes = page.search_for(query)
                    if not boxes:
                        continue
                    text = page.get_text()
                    where = text.lower().find(query.lower())
                    hits.append(
                        {
                            "page": number,
                            "occurrences": len(boxes),
                            "context": (
                                text[max(0, where - 90) : where + 110].replace("\n", " ")
                                if where >= 0
                                else ""
                            ),
                        }
                    )
            return hits

        hits = await asyncio.get_running_loop().run_in_executor(None, _search)
        return ToolResult.success(
            self.name,
            output={"path": str(path), "query": query, "hits": hits,
                    "total": sum(h["occurrences"] for h in hits)},
            observation=(
                f"{sum(h['occurrences'] for h in hits)} match(es) for {query!r} "
                f"on {len(hits)} page(s)"
                if hits
                else f"no match for {query!r} in {path.name}"
            ),
        )


class AnnotatePdfTool(Tool):
    name = "pdf_annotate"
    description = (
        "Draw on a PDF: highlight a phrase, add a note, draw a rectangle, circle "
        "or arrow, or write text on a page. Always writes a new file and leaves "
        "the original untouched."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "PDF to annotate"},
            "action": {
                "type": "string",
                "description": (
                    "highlight | note | rectangle | circle | arrow | text | underline"
                ),
            },
            "target": {
                "type": "string",
                "description": "Phrase to mark, for highlight/underline/note",
            },
            "targets": {
                "type": "array",
                "description": (
                    "Several phrases to mark in one pass. Use this instead of "
                    "repeated calls: each call re-reads the source, so chaining "
                    "single-target calls would discard the earlier marks."
                ),
            },
            "text": {"type": "string", "description": "Content for note/text"},
            "page": {"type": "number", "description": "1-based page for shapes"},
            "rect": {
                "type": "array",
                "description": "[x0,y0,x1,y1] for shapes, in points",
            },
            "colour": {"type": "string", "description": "red, green, blue, yellow..."},
            "output": {"type": "string", "description": "Where to write the copy"},
        },
        "required": ["path", "action"],
    }
    #: Produces a new document rather than modifying one, so this is a create,
    #: not a destructive edit - but it still writes to the user's disk.
    risk = RiskLevel.MEDIUM
    category = "documents"
    requires = ("pymupdf",)
    timeout_seconds = 90.0

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        source = _resolve(args["path"])
        action = str(args["action"]).lower().strip()
        target = _output_path(source, args.get("output"), "annotated")
        colour = COLOURS.get(str(args.get("colour", "red")).lower(), COLOURS["red"])

        if action not in {
            "highlight", "note", "rectangle", "circle", "arrow", "text", "underline"
        }:
            raise ToolError(f"unknown annotation action {action!r}")

        def _annotate() -> Dict[str, Any]:
            import pymupdf

            applied, missing = 0, []
            with pymupdf.open(source) as doc:
                if action in ("highlight", "underline", "note"):
                    phrases = [
                        str(p).strip()
                        for p in (args.get("targets") or [args.get("target")])
                        if str(p or "").strip()
                    ]
                    if not phrases:
                        raise ToolError(f"{action} needs a 'target' phrase to mark")

                    found, absent = set(), []
                    for phrase in phrases:
                        hits = 0
                        for page in doc:
                            for box in page.search_for(phrase):
                                if action == "highlight":
                                    annot = page.add_highlight_annot(box)
                                elif action == "underline":
                                    annot = page.add_underline_annot(box)
                                else:
                                    annot = page.add_text_annot(
                                        box.tl, str(args.get("text") or phrase)
                                    )
                                annot.set_colors(stroke=colour)
                                annot.update()
                                applied += 1
                                hits += 1
                        (found.add(phrase) if hits else absent.append(phrase))

                    # Partial success is still success: marking nine of ten
                    # phrases is useful, as long as the tenth is reported.
                    if not applied:
                        raise ToolError(
                            f"{phrases[0]!r} does not appear in {source.name}"
                            if len(phrases) == 1
                            else f"none of the {len(phrases)} phrases appear in "
                                 f"{source.name}"
                        )
                    missing = absent
                else:
                    index = int(args.get("page") or 1) - 1
                    if not 0 <= index < doc.page_count:
                        raise ToolError(
                            f"page {index + 1} is outside {source.name} "
                            f"(1-{doc.page_count})"
                        )
                    page = doc[index]
                    box = args.get("rect") or self._default_rect(page)
                    rect = pymupdf.Rect(*[float(v) for v in box])

                    if action == "rectangle":
                        page.draw_rect(rect, color=colour, width=2)
                    elif action == "circle":
                        page.draw_oval(rect, color=colour, width=2)
                    elif action == "arrow":
                        page.draw_line(rect.tl, rect.br, color=colour, width=2)
                        page.draw_line(
                            rect.br, (rect.br.x - 12, rect.br.y - 4), color=colour, width=2
                        )
                        page.draw_line(
                            rect.br, (rect.br.x - 4, rect.br.y - 12), color=colour, width=2
                        )
                    else:  # text
                        content = str(args.get("text") or "")
                        if not content:
                            raise ToolError("the text action needs 'text' to write")
                        page.insert_text(rect.tl, content, fontsize=12, color=colour)
                    applied = 1

                doc.save(target)
            return {"applied": applied, "missing": missing}

        result = await asyncio.get_running_loop().run_in_executor(None, _annotate)
        return ToolResult.success(
            self.name,
            output={
                "source": str(source),
                "path": str(target),
                "action": action,
                "annotations": result["applied"],
                "not_found": result["missing"],
            },
            observation=(
                f"{action} x{result['applied']} written to {target.name} "
                f"({target.stat().st_size} bytes); original untouched"
                + (f"; {len(result['missing'])} phrase(s) not found"
                   if result["missing"] else "")
            ),
        )

    @staticmethod
    def _default_rect(page) -> Tuple[float, float, float, float]:
        """A visible box in the middle of the page when none was given."""
        box = page.rect
        return (
            box.width * 0.25, box.height * 0.35,
            box.width * 0.75, box.height * 0.55,
        )


def parse_pages(spec: Optional[str]) -> Optional[List[int]]:
    """Turn '1-5' or '3' into zero-based indices. None means every page."""
    if not spec:
        return None
    text = str(spec).strip()
    try:
        if "-" in text:
            start, end = (int(part) for part in text.split("-", 1))
            return list(range(start - 1, end))
        return [int(text) - 1]
    except ValueError:
        raise ToolError(f"cannot read page range {spec!r}; use '3' or '1-5'")


def document_tools() -> List[Tool]:
    return [ReadPdfTool(), SearchPdfTool(), AnnotatePdfTool()]
