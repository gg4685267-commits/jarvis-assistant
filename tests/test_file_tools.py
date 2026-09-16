"""Tests for the file tools that a live run showed were missing or too thin.

Two failures drove these. Asked "which of my PDFs is biggest", `search_files`
returned bare paths and the model - correctly - answered that it could not tell,
because nothing in the data said how big anything was. Asked to make a folder,
the planner reached for `create_file` because no tool made folders.
"""

from __future__ import annotations

import pytest

from jarvis.tools.base import ToolContext
from jarvis.tools.files.operations import CreateDirectoryTool, SearchFilesTool


@pytest.fixture
def ctx():
    return ToolContext()


@pytest.fixture
def tree(tmp_path):
    """Three files of known, distinct sizes."""
    (tmp_path / "small.pdf").write_bytes(b"x" * 10)
    (tmp_path / "biggest.pdf").write_bytes(b"x" * 5000)
    (tmp_path / "medium.pdf").write_bytes(b"x" * 500)
    (tmp_path / "notes.txt").write_text("ignore me")
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "deep.pdf").write_bytes(b"x" * 20)
    return tmp_path


# ---- search_files --------------------------------------------------------


@pytest.mark.asyncio
async def test_plain_search_still_returns_paths(tree, ctx):
    """The default shape is unchanged; callers relying on it keep working."""
    result = await SearchFilesTool().run({"directory": str(tree), "pattern": "*.pdf"}, ctx)

    assert result.ok
    assert all(isinstance(row, str) for row in result.output)
    assert len(result.output) == 3


@pytest.mark.asyncio
async def test_details_include_the_size_needed_to_compare(tree, ctx):
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "details": True}, ctx
    )

    assert result.ok
    sizes = {row["name"]: row["size_bytes"] for row in result.output}
    assert sizes == {"small.pdf": 10, "biggest.pdf": 5000, "medium.pdf": 500}
    assert all("modified" in row for row in result.output)


@pytest.mark.asyncio
async def test_sorting_by_size_puts_the_largest_first(tree, ctx):
    """The exact question that was unanswerable: which one is biggest."""
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "sort_by": "size"}, ctx
    )

    assert [row["name"] for row in result.output] == [
        "biggest.pdf",
        "medium.pdf",
        "small.pdf",
    ]
    assert "largest biggest.pdf" in result.observation


@pytest.mark.asyncio
async def test_sorting_implies_details(tree, ctx):
    """Sorting by size without the sizes would be an unverifiable claim."""
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "sort_by": "size"}, ctx
    )

    assert all("size_bytes" in row for row in result.output)


@pytest.mark.asyncio
async def test_sorting_by_name_is_alphabetical(tree, ctx):
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "sort_by": "name"}, ctx
    )

    assert [row["name"] for row in result.output] == [
        "biggest.pdf",
        "medium.pdf",
        "small.pdf",
    ]


@pytest.mark.asyncio
async def test_sorted_search_ranks_across_the_whole_directory(tree, ctx):
    """A limit must cap the answer, not the search: otherwise "biggest" means
    "biggest among the first few the filesystem happened to hand back"."""
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "sort_by": "size", "limit": 1}, ctx
    )

    assert len(result.output) == 1
    assert result.output[0]["name"] == "biggest.pdf"


@pytest.mark.asyncio
async def test_unknown_sort_key_is_refused_by_name(tree, ctx):
    from jarvis.tools.base import ToolError

    with pytest.raises(ToolError, match="cannot sort by"):
        await SearchFilesTool().run(
            {"directory": str(tree), "sort_by": "colour"}, ctx
        )


@pytest.mark.asyncio
async def test_recursive_search_reaches_subfolders(tree, ctx):
    result = await SearchFilesTool().run(
        {"directory": str(tree), "pattern": "*.pdf", "recursive": True}, ctx
    )

    assert len(result.output) == 4


# ---- create_directory ----------------------------------------------------


@pytest.mark.asyncio
async def test_creates_a_folder_with_its_parents(tmp_path, ctx):
    target = tmp_path / "desktop" / "demo"

    result = await CreateDirectoryTool().run({"path": str(target)}, ctx)

    assert result.ok
    assert target.is_dir()
    assert "created folder" in result.observation


@pytest.mark.asyncio
async def test_creating_an_existing_folder_succeeds_and_says_so(tmp_path, ctx):
    """Making a folder that is already there is the desired end state, not an
    error - but the report must not imply work that did not happen."""
    target = tmp_path / "demo"
    target.mkdir()

    result = await CreateDirectoryTool().run({"path": str(target)}, ctx)

    assert result.ok
    assert "already existed" in result.observation


@pytest.mark.asyncio
async def test_refuses_when_a_file_is_already_in_the_way(tmp_path, ctx):
    from jarvis.tools.base import ToolError

    clash = tmp_path / "demo"
    clash.write_text("I am a file")

    with pytest.raises(ToolError, match="is a file"):
        await CreateDirectoryTool().run({"path": str(clash)}, ctx)


@pytest.mark.asyncio
async def test_refuses_to_create_inside_windows(ctx):
    from jarvis.tools.base import PolicyViolation

    with pytest.raises(PolicyViolation):
        await CreateDirectoryTool().run({"path": "C:\\Windows\\jarvis-test"}, ctx)


@pytest.mark.asyncio
async def test_dry_run_creates_nothing(tmp_path):
    target = tmp_path / "demo"

    result = await CreateDirectoryTool().run(
        {"path": str(target)}, ToolContext(dry_run=True)
    )

    assert result.ok
    assert not target.exists()
