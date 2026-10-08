"""make_document: write a document the way the user asked, and save it as a PDF.

"Make a PDF on photosynthesis for class 12, two pages, simple Hinglish" is a
writing job first and a file job second:

1. The model writes Markdown. Long, careful writing is DEEP work, so the router
   sends it to Claude when a key is set (Gautam's choice, 2026-10-08) and to
   the local model otherwise - which works, but writes weaker documents.
2. Markdown becomes HTML with raw HTML switched off, inside a page whose
   Content-Security-Policy allows no scripts and no network: whatever the
   model wrote, rendering it cannot run code or fetch anything.
3. Edge, which every Windows machine has, prints that page to PDF headless,
   in a throwaway profile so it never touches the user's open browser. Its
   fonts include Devanagari (Nirmala UI), so Hindi renders properly.

The file lands in Documents\\JARVIS and never overwrites an existing one.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..core.types import RiskLevel
from .base import Tool, ToolContext, ToolError, ToolResult

logger = logging.getLogger("jarvis.tool.documents")

WRITER_PROMPT = """You write documents for Gautam, a student in India, exactly as he asks.

Output the document itself as Markdown and nothing else: no preamble, no
closing offer, no code fence around the whole thing. Begin with a "# " title.
Use headings, short paragraphs, bullet lists, and tables where they help.
Follow his instructions on length, level, tone and language. Hindi means
Devanagari; Hinglish means Hindi in Latin letters mixed with English.
Be accurate; where a fact is uncertain, say so in the text rather than invent it."""

PAGE = """<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>{title}</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm; }}
  body {{ font-family: "Segoe UI", "Nirmala UI", "Mangal", Arial, sans-serif;
         font-size: 11.5pt; line-height: 1.55; color: #1b1f24; }}
  h1 {{ font-size: 22pt; color: #0b3d91; border-bottom: 2px solid #0b3d91;
       padding-bottom: 6px; margin: 0 0 14px; }}
  h2 {{ font-size: 15pt; color: #0b3d91; margin: 20px 0 8px; }}
  h3 {{ font-size: 12.5pt; margin: 16px 0 6px; }}
  p, li {{ text-align: justify; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 10.5pt; }}
  th, td {{ border: 1px solid #c8ced6; padding: 5px 8px; vertical-align: top; }}
  th {{ background: #eef3fb; }}
  code, pre {{ font-family: Consolas, monospace; font-size: 10pt; background: #f4f6f8; }}
  pre {{ padding: 8px; white-space: pre-wrap; }}
  blockquote {{ border-left: 3px solid #0b3d91; margin: 10px 0; padding: 2px 12px; color: #444; }}
  h1, h2, h3 {{ break-after: avoid; }}
  table, pre, blockquote {{ break-inside: avoid; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""

#: Windows forbids these in file names; everything else, Devanagari included, is fine.
_BAD_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_FENCE = re.compile(r"^```(?:markdown|md)?\s*\n(.*?)\n```\s*$", re.S)


def documents_dir() -> Path:
    """Documents\\JARVIS, following OneDrive redirection like Explorer does."""
    from .computer.open_targets import known_folder

    base = known_folder("documents") or (Path.home() / "Documents")
    return base / "JARVIS"


def clean_markdown(text: str) -> str:
    """The document, without a fence the model wrapped around all of it."""
    text = (text or "").strip()
    fenced = _FENCE.match(text)
    return fenced.group(1).strip() if fenced else text


def title_of(markdown: str, fallback: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or fallback
    return fallback


def safe_filename(title: str, limit: int = 70) -> str:
    name = _BAD_NAME_CHARS.sub("", title).strip().strip(".")
    name = re.sub(r"\s+", " ", name)[:limit].strip()
    return name or "Document"


def unique_path(folder: Path, stem: str, suffix: str = ".pdf") -> Path:
    candidate = folder / f"{stem}{suffix}"
    n = 2
    while candidate.exists():
        candidate = folder / f"{stem} ({n}){suffix}"
        n += 1
    return candidate


def to_html(markdown: str, title: str) -> str:
    from markdown_it import MarkdownIt

    # html=False: any HTML the model wrote is shown as text, never rendered.
    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")
    lang = "hi" if re.search(r"[\u0900-\u097F]", markdown) else "en"
    return PAGE.format(lang=lang, title=html.escape(title), body=md.render(markdown))


def find_edge() -> Optional[str]:
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return shutil.which("msedge")


async def edge_print_to_pdf(page_html: str, out: Path, timeout_s: float = 60.0) -> None:
    edge = find_edge()
    if edge is None:
        raise ToolError("Microsoft Edge was not found, and it is what turns the document into a PDF")
    with tempfile.TemporaryDirectory(prefix="jarvis-pdf-") as work:
        source = Path(work) / "document.html"
        source.write_text(page_html, encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            edge,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            # Its own profile: with the user's profile, a running Edge would
            # swallow the request and this one would exit without printing.
            f"--user-data-dir={Path(work) / 'profile'}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out}",
            source.as_uri(),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            raise ToolError("Edge took too long to make the PDF")
    if not out.is_file() or out.stat().st_size == 0:
        raise ToolError("Edge did not produce the PDF")


class MakeDocumentTool(Tool):
    name = "make_document"
    description = (
        "Write a document - notes, an assignment, a report, a letter - on a topic, following "
        "the user's instructions (length, level, language, sections), and save it as a PDF in "
        "Documents\\JARVIS. Returns the file's path, which a later step can send or open."
    )
    parameters = {
        "type": "object",
        "properties": {
            "topic": {"type": "string", "description": "What the document is about"},
            "instructions": {
                "type": "string",
                "description": "How to write it: length, level, language, sections, tone",
            },
            "filename": {"type": "string", "description": "File name without extension, optional"},
        },
        "required": ["topic"],
    }
    risk = RiskLevel.LOW  # writes one new file; overwrites nothing
    category = "documents"
    timeout_seconds = 420.0

    def __init__(self, llm: Any = None, out_dir: Optional[Path] = None,
                 render: Callable[[str, Path], Any] = edge_print_to_pdf) -> None:
        super().__init__()
        self.llm = llm
        self.out_dir = out_dir
        self.render = render

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        topic = str(args.get("topic") or "").strip()
        if not topic:
            raise ToolError("there is no topic to write about")
        if self.llm is None:
            raise ToolError("no model is configured to write the document")
        instructions = str(args.get("instructions") or "").strip()
        folder = Path(self.out_dir) if self.out_dir else documents_dir()
        if ctx.dry_run:
            return ToolResult.success(self.name, output={"folder": str(folder)},
                                      observation=f"would write a PDF on {topic!r} into {folder}")

        from ..brain.models import Message, Tier

        request = f"Topic: {topic}"
        if instructions:
            request += f"\nInstructions: {instructions}"
        reply = await self.llm.chat_completion(
            [Message(role="system", content=WRITER_PROMPT), Message(role="user", content=request)],
            tier=Tier.DEEP,
            max_tokens=32000,
            effort="high",
        )
        markdown = clean_markdown(reply.get("content", "") if isinstance(reply, dict) else str(reply))
        if len(markdown) < 40:
            raise ToolError("the model returned no usable document")

        title = title_of(markdown, topic)
        folder.mkdir(parents=True, exist_ok=True)
        asked = re.sub(r"\.pdf$", "", str(args.get("filename") or "").strip(), flags=re.I)
        stem = safe_filename(asked or title)
        out = unique_path(folder, stem)
        await self.render(to_html(markdown, title), out)

        writer = reply.get("provider", "?") if isinstance(reply, dict) else "?"
        logger.info(f"document: {out.name} ({out.stat().st_size} bytes, written by {writer})")
        return ToolResult.success(
            self.name,
            output={"path": str(out), "title": title, "written_by": writer},
            observation=f"saved {out.name} in {folder}",
        )
