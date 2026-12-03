"""session.about, what the web client's About window and the MCP tool show.

Pinned here:
  * the summary: the package's name and its docstring's first line, the
    version line exactly as the diagnostics report's second line, the
    three About texts as the package constants give them, under their
    headings, and the documents with each file's line (name, lines, size,
    path) and the links that open them; it needs no deck;
  * a document's text is the file as it reads, unchanged, with the same
    line; a missing file is refused, naming the path looked at, and the
    summary says why it is missing instead of failing;
  * README's Copyright, Acknowledgment and License sections carry the
    constants' words exactly (README's code marks dropped), so the two
    never drift.
Reads files only; no deck is loaded.
"""
import re
from pathlib import Path

import pytest

import ion_gym
from ion_gym.engine import CommandRefused, Session
from ion_gym.engine import diagnostics as D
from ion_gym.engine.commands import session_cmds as S
from ion_gym.engine.dispatch import Dispatcher

ROOT = Path(__file__).resolve().parent.parent
CONSTANTS = (ion_gym.COPYRIGHT, ion_gym.ACKNOWLEDGMENT, ion_gym.LICENSE_NOTICE)


def _run(args):
    return Dispatcher(Session()).run("session.about", args)


def test_summary_texts_version_line_and_documents():
    r = _run({})
    assert r["title"] == "About ion_gym"
    assert r["name"] == "ion_gym"
    assert ion_gym.__doc__.splitlines()[0] == (f"{r['name']} — "
                                               f"{r['tagline']}.")
    # one source with the diagnostics report: its second line
    report = D.report(Session())["text"].splitlines()
    assert r["version_line"] == report[1] == D.version_line(r["versions"])
    assert r["versions"]["ion_gym"] == ion_gym.__version__
    assert [(b["id"], b["heading"], tuple(b["paragraphs"]))
            for b in r["blocks"]] == [
        ("copyright", *ion_gym.COPYRIGHT),
        ("acknowledgment", *ion_gym.ACKNOWLEDGMENT),
        ("license", *ion_gym.LICENSE_NOTICE)]
    docs = {d["id"]: d for d in r["documents"]}
    assert list(docs) == ["license", "notices", "web_licenses",
                          "inter_license"]
    lic = docs["license"]
    path = ROOT / "LICENSE"
    assert lic["found"] and lic["path"] == str(path)
    n = len(path.read_text(encoding="utf-8").splitlines())
    kb = round(path.stat().st_size / 1024, 1)
    assert lic["line"] == f"LICENSE · {n} lines · {kb:.1f} KB · {path}"
    assert "text" not in lic
    assert all(d["found"] for d in docs.values()), docs
    assert r["links"] == [
        dict(id="license", label="Full license text", documents=["license"]),
        dict(id="notices", label="Third-party notices",
             documents=["notices", "web_licenses", "inter_license"])]


def test_document_text_unchanged_and_a_missing_file_refused(tmp_path,
                                                            monkeypatch):
    got = _run({"document": "notices"})["document"]
    path = ROOT / "THIRD_PARTY_NOTICES.md"
    assert got["text"] == path.read_text(encoding="utf-8")
    assert got["label"] == "Third-party notices"
    assert got["line"].startswith("THIRD_PARTY_NOTICES.md · ")
    assert got["line"].endswith(f" · {path}")
    inter = _run({"document": "inter_license"})["document"]
    assert inter["path"] == str(ROOT / "ion_gym" / "web" / "static" /
                                "INTER_FONT_LICENSE.txt")

    # an installation without the top-level files: the summary says why,
    # a read is refused naming the path looked at
    pkg = tmp_path / "site" / "ion_gym"
    pkg.mkdir(parents=True)
    monkeypatch.setattr(S, "_package_dir", lambda: pkg)
    missing = tmp_path / "site" / "THIRD_PARTY_NOTICES.md"
    docs = {d["id"]: d for d in _run({})["documents"]}
    assert not docs["notices"]["found"] and "line" not in docs["notices"]
    assert docs["notices"]["why"].startswith(
        f"THIRD_PARTY_NOTICES.md is not in this installation: no file "
        f"{missing}. It ships at the top level")
    with pytest.raises(CommandRefused, match=re.escape(str(missing))):
        _run({"document": "notices"})
    with pytest.raises(CommandRefused, match="web/static"):
        _run({"document": "web_licenses"})
    assert S.about_summary()["blocks"][0]["paragraphs"] == list(
        ion_gym.COPYRIGHT[1])


def _readme_sections():
    """{heading: [paragraph, ...]} for README's level-2 sections, each
    paragraph's lines joined by spaces and its code marks dropped."""
    out, heading, para = {}, None, []
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            out[heading] = []
        elif heading is not None and line.strip():
            para.append(line.strip())
        elif heading is not None and para:
            out[heading].append(" ".join(para))
            para = []
        else:
            continue        # a blank line outside a paragraph: nothing to end
    if heading is not None and para:
        out[heading].append(" ".join(para))
    return {h: [p.replace("`", "") for p in ps] for h, ps in out.items()}


def test_readme_carries_the_about_texts_word_for_word():
    readme = _readme_sections()
    for heading, paragraphs in CONSTANTS:
        assert readme.get(heading) == list(paragraphs), heading
