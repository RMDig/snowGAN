"""Guards for the instructions coding agents read (AGENTS.md).

Every tool must see the same rules, and most fail silently when they don't:
some truncate a long file, and some prefer their own file over AGENTS.md. Code
and docs cite the rules by section number, so a renumbering or a stale file
name leaves dangling references. This repo is also public, so AGENTS.md must
not pick up private detail. Needs no TensorFlow and no dataset.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENTS_MD = REPO_ROOT / "AGENTS.md"
THIS_FILE = Path(__file__).resolve()

# Antigravity truncates a rules file past 24,000 bytes without saying so; Codex
# stops at 32 KiB. The lower limit binds.
MAX_BYTES = 24_000

# Files some tools read instead of, or ahead of, AGENTS.md.
SHADOWING_FILES = [
    "CLAUDE.md",
    "CLAUDE.local.md",
    ".claude/CLAUDE.md",
    ".clinerules",
    ".cursorrules",
    ".github/copilot-instructions.md",
    ".rules",
    ".windsurfrules",
    "AGENT.md",
    "AGENTS.override.md",
    "GEMINI.md",
]

# pattern -> why it must not appear in a public, tool-neutral file
FORBIDDEN = {
    r"/(?:Users|home)/\w+": "a personal home path",
    r"\b(?!git@)[\w.+-]+@[\w-]+\.[\w.]+": "an email address",
    r"AskUserQuestion|subagent|Agent tool": "one vendor's tool name",
}

RETIRED_NAME = "CLAUDE.md"


@pytest.fixture(scope="module")
def agents_md() -> str:
    return AGENTS_MD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tracked_text_files() -> dict[Path, str]:
    """Every git-tracked UTF-8 file except this one, which must name the retired file."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO_ROOT, check=True, capture_output=True
    ).stdout.decode("utf-8")
    files: dict[Path, str] = {}
    for name in filter(None, listing.split("\0")):
        path = REPO_ROOT / name
        if path.resolve() == THIS_FILE or not path.is_file():
            continue
        try:
            files[path] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary (images, weights): cannot cite a rules file
    assert len(files) > 50, f"only {len(files)} tracked text files found; the scan is broken"
    return files


def test_agents_md_fits_every_tool() -> None:
    size = len(AGENTS_MD.read_bytes())
    assert size <= MAX_BYTES, f"AGENTS.md is {size} bytes; tools drop the end past {MAX_BYTES}"


def test_gemini_cli_reads_agents_md() -> None:
    settings = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    assert settings["context"]["fileName"] == ["AGENTS.md"]


@pytest.mark.parametrize("name", SHADOWING_FILES)
def test_no_file_shadows_agents_md(name: str) -> None:
    assert not (REPO_ROOT / name).exists(), f"{name} would compete with AGENTS.md; fold it in"


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_no_private_or_vendor_detail(agents_md: str, pattern: str) -> None:
    match = re.search(pattern, agents_md)
    assert match is None, f"AGENTS.md contains {FORBIDDEN[pattern]}"


def test_links_exist(agents_md: str) -> None:
    links = re.findall(r"\]\((?!https?://)([^)#]+)", agents_md)
    assert links, "the link pattern stopped matching anything"
    missing = sorted({p for p in links if not (REPO_ROOT / p).exists()})
    assert not missing, f"AGENTS.md points at missing files: {missing}"


def test_nothing_cites_the_retired_rules_file(tracked_text_files: dict[Path, str]) -> None:
    # AGENTS.md names the retired file once, to say it must not come back.
    stale = sorted(
        str(p.relative_to(REPO_ROOT))
        for p, text in tracked_text_files.items()
        if p != AGENTS_MD and RETIRED_NAME in text
    )
    assert not stale, f"these still cite {RETIRED_NAME}; the rules live in AGENTS.md: {stale}"


def test_cited_sections_exist(agents_md: str, tracked_text_files: dict[Path, str]) -> None:
    sections = set(re.findall(r"^## (\d+)\. ", agents_md, flags=re.MULTILINE))
    # `AGENTS.md §5`, `[AGENTS.md](../AGENTS.md) §9`, `AGENTS.md §1.3`
    citation = re.compile(r"AGENTS\.md(?:\]\([^)]*\))? §(\d+)")
    cited: dict[str, set[str]] = {}
    for path, text in tracked_text_files.items():
        for number in citation.findall(text):
            cited.setdefault(number, set()).add(str(path.relative_to(REPO_ROOT)))
    assert len(cited) >= 5, f"only sections {sorted(cited)} found cited; the pattern is broken"
    dangling = {n: sorted(files) for n, files in cited.items() if n not in sections}
    assert not dangling, f"citations to AGENTS.md sections that don't exist: {dangling}"
