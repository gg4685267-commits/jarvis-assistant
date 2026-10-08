"""make_document: model writes Markdown, Edge prints it; both faked here.

The real Edge render was verified live on 2026-10-08 (Hindi, a table, and an
injected <script> shown as text), and a real document was written end to end
by the local model through the router in 24 s.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from jarvis.tools.base import ToolContext, ToolError
from jarvis.tools import make_document as md

DOC = "# Newton's Laws\n\n## Law 1\nAn object stays at rest.\n\n| Law | Idea |\n|---|---|\n| 1 | Inertia |\n"


class FakeRouter:
    def __init__(self, text=DOC, provider="anthropic"):
        self.text, self.provider, self.calls = text, provider, []

    async def chat_completion(self, messages, **options):
        self.calls.append((messages, options))
        return {"content": self.text, "provider": self.provider}


def make(tmp_path, router=None):
    rendered = []

    async def render(page, out: Path):
        rendered.append(page)
        out.write_bytes(b"%PDF-1.7 fake")

    tool = md.MakeDocumentTool(llm=router or FakeRouter(), out_dir=tmp_path, render=render)
    return tool, rendered


def run(tool, args):
    return asyncio.run(tool.run(args, ToolContext()))


def test_writes_a_pdf_named_after_the_title(tmp_path):
    tool, rendered = make(tmp_path)
    result = run(tool, {"topic": "newton", "instructions": "one page"})
    assert Path(result.output["path"]) == tmp_path / "Newton's Laws.pdf"
    assert result.output["written_by"] == "anthropic"
    assert "<table>" in rendered[0] and "<h1>Newton's Laws</h1>" in rendered[0]


def test_asks_for_deep_work_with_high_effort_and_room_to_write(tmp_path):
    router = FakeRouter()
    tool, _ = make(tmp_path, router)
    run(tool, {"topic": "newton", "instructions": "class 11"})
    messages, options = router.calls[0]
    assert options["tier"].value == "deep"
    assert options["effort"] == "high" and options["max_tokens"] >= 16000
    assert "Instructions: class 11" in messages[1].content


def test_never_overwrites_an_existing_file(tmp_path):
    (tmp_path / "Newton's Laws.pdf").write_bytes(b"old")
    tool, _ = make(tmp_path)
    result = run(tool, {"topic": "newton"})
    assert Path(result.output["path"]).name == "Newton's Laws (2).pdf"
    assert (tmp_path / "Newton's Laws.pdf").read_bytes() == b"old"


def test_model_html_is_shown_as_text_not_rendered():
    page = md.to_html("# T\n\n<script>alert(1)</script>\n\n<img src=http://x/y.png>", "T")
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "<img" not in page
    assert "default-src 'none'" in page  # nothing can load or run anyway


def test_hindi_documents_are_marked_hindi():
    assert 'lang="hi"' in md.to_html("# नोट्स\n\nप्रकाश", "नोट्स")


def test_a_fence_around_the_whole_document_is_removed():
    assert md.clean_markdown("```markdown\n# Title\n\ntext\n```") == "# Title\n\ntext"


def test_file_names_keep_hindi_but_drop_forbidden_characters():
    assert md.safe_filename('Notes: "Light" / Prakash?') == "Notes Light Prakash"
    assert md.safe_filename("प्रकाश संश्लेषण") == "प्रकाश संश्लेषण"
    assert md.safe_filename("???") == "Document"


def test_empty_model_output_is_an_error_not_an_empty_pdf(tmp_path):
    tool, rendered = make(tmp_path, FakeRouter(text="ok"))
    with pytest.raises(ToolError):
        run(tool, {"topic": "newton"})
    assert rendered == []


def test_dry_run_writes_nothing(tmp_path):
    router = FakeRouter()
    tool, rendered = make(tmp_path, router)
    asyncio.run(tool.run({"topic": "x"}, ToolContext(dry_run=True)))
    assert router.calls == [] and rendered == []


def test_a_filename_given_with_pdf_is_not_doubled(tmp_path):
    tool, _ = make(tmp_path)
    result = run(tool, {"topic": "x", "filename": "photosynthesis_class12.pdf"})
    assert Path(result.output["path"]).name == "photosynthesis_class12.pdf"
