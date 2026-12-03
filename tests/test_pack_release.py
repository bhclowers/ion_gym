"""pack_release --bump writes the new __version__ only on a real cut,
after every check: a dry run says what the version would become and
leaves the file as it was; a cut refused (a file over the size guard, a
zip already there) leaves it too; a cut writes it and the zip carries it.
Run on a scratch tree of two files (repo_root pointed at it), cut into a
scratch folder; the real tree and its version are never touched."""
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "internal" / "tools"


@pytest.fixture
def pack(monkeypatch, tmp_path):
    if not (TOOLS / "pack_release.py").is_file():
        pytest.skip("pack_release check NOT RUN: no development tree (this "
                    "checkout is the public cut, which carries no packer)")
    monkeypatch.syspath_prepend(str(TOOLS))
    import pack_release
    tree = tmp_path / "tree"
    (tree / "ion_gym").mkdir(parents=True)
    (tree / "ion_gym" / "__init__.py").write_text('__version__ = "7"\n')
    monkeypatch.setattr(pack_release, "repo_root", lambda: tree)
    return pack_release, tree


def _version(tree):
    return (tree / "ion_gym" / "__init__.py").read_text()


def test_bump_is_written_only_on_a_cut(pack, tmp_path, capsys):
    pr, tree = pack
    out = tmp_path / "out"
    out.mkdir()
    # a dry run: says what it would become, writes nothing
    assert pr.main(["--bump"]) == 0
    assert "7 -> 8 with --cut; this dry run leaves" in capsys.readouterr().out
    assert _version(tree) == '__version__ = "7"\n'
    # a cut refused, after the bump was worked out: a zip already there
    (out / "ion_gym_8_dev.zip").write_text("a cut that exists")
    assert pr.main(["--bump", "--cut", "--outdir", str(out)]) == 2
    assert _version(tree) == '__version__ = "7"\n'
    (out / "ion_gym_8_dev.zip").unlink()
    # a cut refused for a file over the size guard
    big = tree / "big.bin"
    big.write_bytes(b"0" * (pr.MAX_FILE_KB + 1) * 1024)
    assert pr.main(["--bump", "--cut", "--outdir", str(out)]) == 2
    assert _version(tree) == '__version__ = "7"\n'
    assert list(out.iterdir()) == []
    big.unlink()
    # a cut: the bump is written, and the zip carries it
    assert pr.main(["--bump", "--cut", "--outdir", str(out)]) == 0
    assert _version(tree) == '__version__ = "8"\n'
    with zipfile.ZipFile(out / "ion_gym_8_dev.zip") as z:
        assert z.read("ion_gym_8_dev/ion_gym/__init__.py").decode() == \
            '__version__ = "8"\n'
    sys.modules.pop("pack_release", None)
