"""POST /api/upload: a deck .json and its .stl files, installed with
io.stl_upload.install_stl_payload and loaded with deck.load_json (an
ordinary, recorded command), through Starlette's in-process test client.

  * a plain deck loads from its JSON alone;
  * an STL deck loads with its meshes: they are installed in the uploads
    folder, content-addressed, and the loaded deck points there;
  * .stl files with no .json (the mesh form) are staged by their content
    and nothing loads; a file that is not an STL is its own row, with the
    reason; the manifest the answer carries is what deck.mesh_sizing takes;
  * refused by name: a missing mesh, mesh bytes that are not the deck's,
    several .json, a file that is neither, a document that is not a
    deck, a body that is not a multipart form, a form field, a deck naming
    a file outside the server's allowed folders (the installed meshes, in
    the uploads folder, are inside them);
  * refused by name: a mesh or file name with a folder part or a control
    character (the deck must read exactly the file that was installed and
    checked; a NUL names no file), and an
    upload over the size limit, whether or not it declares its length;
  * a refused deck leaves no installed meshes behind (an earlier install
    of the same meshes is kept), and the install note says "verified"
    only of meshes the deck's manifest covers.
The STL deck here is the toy quadrupole (tests/support/toy_decks.py),
except where a shipped deck is only read and loaded.
"""
import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from starlette.testclient import TestClient  # noqa: E402

from ion_gym.web.app import create_app  # noqa: E402
from tests.support import toy_decks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
EINZEL = EX / "einzel_round_r-z.json"
QUAD = EX / "quadrupole_stl_rods_full_3-d.json"
PORT = 8766
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "upload-test-token-3fJ8sLq0Wv"


def _meshes():
    doc = json.loads(QUAD.read_text(encoding="utf-8"))
    names = [el["stl"] for el in doc["geometry"]["electrodes"]
             if el.get("stl")]
    folder = QUAD.parent / doc["geometry"]["stl_dir"]
    return {n: (folder / n).read_bytes() for n in names}


@pytest.fixture
def uploads(tmp_path):
    return tmp_path / "uploads"


@pytest.fixture
def client(tmp_path, uploads):
    app = create_app(token=TOKEN, port=PORT, uploads=uploads,
                     static_dir=tmp_path / "no_static")
    with TestClient(app, base_url=BASE,
                    headers={"Authorization": f"Bearer {TOKEN}"}) as c:
        yield c


def _upload(client, files, status):
    r = client.post("/api/upload", files=[
        ("files", (name, data, "application/octet-stream"))
        for name, data in files])
    assert r.status_code == status, r.text
    return r.json()


def _upload_raw(client, name, data, status):
    """One file part whose name is sent byte for byte (a client may send a
    control character there; the test client would percent-escape it)."""
    b = "toyboundary"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; "
            f"filename=\"{name}\"\r\nContent-Type: application/octet-stream"
            f"\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = client.post("/api/upload", content=body, headers={
        "Content-Type": f"multipart/form-data; boundary={b}"})
    assert r.status_code == status, r.text
    return r.json()


def test_plain_deck_uploads_and_loads(client):
    out = _upload(client, [(EINZEL.name, EINZEL.read_bytes())], 200)
    assert out["ok"] and out["command"] == "deck.load_json"
    assert out["notes"] == []
    assert out["state"]["deck"] == json.loads(EINZEL.read_text())["name"]
    assert out["history_length"] == 1
    script = client.get("/api/script").json()["script"]
    assert [s["cmd"] for s in script] == ["deck.load_json"]


def test_stl_deck_uploads_with_its_meshes(client, uploads):
    meshes = _meshes()
    assert len(meshes) == 4 and all(n.endswith(".STL") for n in meshes)
    out = _upload(client, [(QUAD.name, QUAD.read_bytes()),
                           *meshes.items()], 200)
    assert out["ok"] and out["command"] == "deck.load_json"
    assert "installed" in out["notes"][0]
    assert out["state"]["deck"] == json.loads(QUAD.read_text())["name"]
    # one content-addressed folder holding exactly the meshes, byte for
    # byte, and the loaded deck points at it
    (folder,) = [p for p in uploads.iterdir() if p.is_dir()]
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == meshes
    shown = client.post("/api/command", json={
        "name": "deck.show", "args": {"section": "geometry"}}).json()
    assert shown["ok"], shown
    assert Path(shown["result"]["value"]["stl_dir"]) == folder.resolve()
    # the same deck again, as JSON alone, resolves from that install
    out = _upload(client, [(QUAD.name, QUAD.read_bytes())], 200)
    assert out["ok"] and "previous install" in out["notes"][0]


def test_missing_and_wrong_meshes_are_refused(client):
    meshes = _meshes()
    first = sorted(meshes)[0]
    out = _upload(client, [(QUAD.name, QUAD.read_bytes())] +
                  [(n, b) for n, b in meshes.items() if n != first], 422)
    assert out["kind"] == "refused" and out["command"] == "upload"
    assert first in out["message"] and "did not arrive" in out["message"]
    # the JSON alone, with no earlier install to resolve from
    out = _upload(client, [(QUAD.name, QUAD.read_bytes())], 422)
    assert "did not arrive" in out["message"]
    # bytes that are not the meshes the manifest names
    bad = dict(meshes)
    bad[first] = meshes[first] + b"\n"
    out = _upload(client, [(QUAD.name, QUAD.read_bytes()), *bad.items()],
                  422)
    assert "stl_manifest" in out["message"] and first in out["message"]
    # nothing was loaded
    assert client.get("/api/state").json()["deck"] is None


def test_upload_refusals_by_name(client):
    deck = (EINZEL.name, EINZEL.read_bytes())
    # (.stl files with no .json are the mesh form:
    # test_meshes_alone_are_staged)
    out = _upload(client, [deck, ("other.json", EINZEL.read_bytes())], 422)
    assert "exactly one deck .json" in out["message"]
    assert "other.json" in out["message"]
    out = _upload(client, [deck, ("notes.txt", b"hello")], 422)
    assert "notes.txt" in out["message"] and "not part of a deck" in \
        out["message"]
    out = _upload(client, [("x.json", b'{"a": 1}')], 422)
    assert "x.json is not a deck" in out["message"]
    out = _upload(client, [("x.json", b"{nope")], 422)
    assert "not UTF-8 JSON" in out["message"]
    out = _upload(client, [("x.json", b"\xff\xfe")], 422)
    assert "not UTF-8 JSON" in out["message"]
    # a file the deck names inside its JSON must lie in the server's
    # allowed folders (this repository's pyproject.toml does not)
    named = json.loads(EINZEL.read_text(encoding="utf-8"))
    named["source"]["births_file"] = str(ROOT / "pyproject.toml")
    out = _upload(client, [("named.json", json.dumps(named).encode())], 422)
    assert out["command"] == "deck.load_json"
    assert "source.births_file" in out["message"] and \
        "outside the allowed folders" in out["message"]
    r = client.post("/api/upload", json={"name": "deck.load_json"})
    assert r.status_code == 422 and "multipart" in r.json()["message"]
    r = client.post("/api/upload", data={"note": "x"}, files=[
        ("files", (EINZEL.name, EINZEL.read_bytes(), "application/json"))])
    assert r.status_code == 422 and "'note'" in r.json()["message"]
    assert client.get("/api/state").json()["deck"] is None


def test_meshes_alone_are_staged(client, uploads):
    """The mesh form: .stl files with no .json are staged one by one by
    their content and nothing is loaded; a file that is not an STL is its
    own row with the reason, not a refusal of the upload; the manifest is
    what the engine's mesh commands take."""
    meshes = {f: t.encode() for f, t in toy_decks._stl_meshes().items()}
    junk = ("junk.stl", b"solid x\nendsolid x\n")
    out = _upload(client, [*meshes.items(), junk], 200)
    assert out["ok"] and out["command"] == "upload"
    rows = {r["file"]: r for r in out["result"]["meshes"]}
    assert not rows["junk.stl"]["staged"]
    assert "no triangles" in rows["junk.stl"]["reason"]
    man = out["result"]["manifest"]
    assert sorted(man) == sorted(meshes)
    assert all(rows[f]["staged"] and rows[f]["faces"] == 12 for f in meshes)
    assert client.get("/api/state").json()["deck"] is None
    sized = client.post("/api/command", json={
        "name": "deck.mesh_sizing", "args": {"meshes": man}}).json()
    assert sized["ok"] and sized["result"]["deck_name"] == "user_mesh_deck"
    # refused by name, as a deck's meshes are: a folder part, a name twice
    out = _upload(client, [("sub/rod.stl", b"x")], 422)
    assert "folder part" in out["message"]
    first = sorted(meshes)[0]
    # a control character in a name is refused by name too (a NUL was an
    # HTTP 500 from the write), and nothing is staged
    staged = sorted(uploads.iterdir())
    for bad, code in (("x\x00y.stl", "U+0000"), ("x\x01y.stl", "U+0001")):
        out = _upload_raw(client, bad, meshes[first], 422)
        assert (f"{bad!r} (a control character ({code}))" in out["message"]
                and "not bare file names" in out["message"])
    assert sorted(uploads.iterdir()) == staged
    out = _upload(client, [(first, meshes[first]), (first, meshes[first])],
                  422)
    assert "more than once" in out["message"] and first in out["message"]


def test_upload_needs_the_token(tmp_path, uploads):
    app = create_app(token=TOKEN, port=PORT, uploads=uploads,
                     static_dir=tmp_path / "no_static")
    with TestClient(app, base_url=BASE) as anon:
        r = anon.post("/api/upload", files=[
            ("files", (EINZEL.name, EINZEL.read_bytes(), "application/json"))])
    assert r.status_code == 401 and not uploads.exists()


def _toy_stl(tmp_path):
    """The toy STL quadrupole as (deck dict, {mesh name: bytes})."""
    folder = tmp_path / "toy"
    doc = json.loads(toy_decks.write("xyz_stl_rf", folder).read_text(
        encoding="utf-8"))
    meshes = {el["stl"]: (folder / el["stl"]).read_bytes()
              for el in doc["geometry"]["electrodes"] if el.get("stl")}
    return doc, meshes


def _installs(uploads):
    return sorted(p.name for p in uploads.iterdir()) if uploads.exists() \
        else []


def test_a_name_with_a_folder_part_is_refused(client, uploads, tmp_path):
    doc, meshes = _toy_stl(tmp_path)
    first = sorted(meshes)[0]
    # the deck names a mesh through a folder: refused before anything is
    # installed (the mesh would be installed under its bare name while the
    # deck reads another file)
    for bad, why in ((f"../{first}", "folder part"),
                     (f"sub/{first}", "folder part"),
                     (f"sub\\{first}", "folder part"),
                     (f"\x00{first}", "control character (U+0000)")):
        d = copy.deepcopy(doc)
        g = d["geometry"]
        for el in g["electrodes"]:
            if el.get("stl") == first:
                el["stl"] = bad
        g["stl_manifest"][bad] = g["stl_manifest"].pop(first)
        out = _upload(client, [("deck.json", json.dumps(d).encode()),
                               *meshes.items()], 422)
        assert why in out["message"] and first in out["message"]
    # a file part whose name has a folder part
    out = _upload(client, [("deck.json", json.dumps(doc).encode()),
                           *[(f"../{n}" if n == first else n, b)
                             for n, b in meshes.items()]], 422)
    assert "folder part" in out["message"] and first in out["message"]
    assert _installs(uploads) == []
    assert client.get("/api/state").json()["deck"] is None


def test_verified_is_said_only_of_manifest_meshes(client, uploads,
                                                  tmp_path):
    doc, meshes = _toy_stl(tmp_path)
    first = sorted(meshes)[0]
    # a manifest that leaves a mesh out: deck.load_json's STL preflight
    # refuses it by name (stl_resolve.preflight_stls, the rule every STL
    # build applies), and the refused upload leaves no installed meshes
    partial = json.loads(json.dumps(doc))
    del partial["geometry"]["stl_manifest"][first]
    out = _upload(client, [("deck.json", json.dumps(partial).encode()),
                           *meshes.items()], 422)
    assert "NOT IN MANIFEST" in out["message"] and first in out["message"]
    assert _installs(uploads) == []
    # no manifest at all: installed, and nothing is called verified
    bare = json.loads(json.dumps(doc))
    del bare["geometry"]["stl_manifest"]
    out = _upload(client, [("deck.json", json.dumps(bare).encode()),
                           *meshes.items()], 200)
    note = out["notes"][0]
    assert "installed" in note and "no manifest to verify against" in note
    assert "verified against" not in note


def test_an_upload_over_the_size_limit_is_refused(client, uploads,
                                                  monkeypatch):
    from ion_gym.web import app as web_app
    monkeypatch.setattr(web_app, "UPLOAD_MAX_BYTES", 4096)
    # trailing spaces keep the deck valid JSON while it outgrows the limit
    data = EINZEL.read_bytes() + b" " * 8192
    out = _upload(client, [(EINZEL.name, data)], 413)
    assert out["command"] == "upload" and "4,096 bytes" in out["message"]
    assert "before it was read" in out["message"]      # its declared length
    # the same body sent in chunks, declaring no length: counted as it
    # arrives
    boundary = "toy-upload-boundary"
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="files"; '
            f'filename="{EINZEL.name}"\r\nContent-Type: application/json'
            f'\r\n\r\n').encode() + data + f"\r\n--{boundary}--\r\n".encode()

    def chunks():
        for i in range(0, len(body), 1024):
            yield body[i:i + 1024]

    r = client.post("/api/upload", content=chunks(), headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413, r.text
    assert "4,096 bytes" in r.json()["message"]
    assert "as it arrived" in r.json()["message"]
    assert client.get("/api/state").json()["deck"] is None
    assert _installs(uploads) == []


def test_a_refused_deck_leaves_no_meshes_behind(client, uploads, tmp_path):
    doc, meshes = _toy_stl(tmp_path)
    bad = copy.deepcopy(doc)
    bad["source"]["seed"] = -1                 # deck.load_json refuses it
    files = [("deck.json", json.dumps(bad).encode()), *meshes.items()]
    out = _upload(client, files, 422)
    assert out["command"] == "deck.load_json" and "seed" in out["message"]
    assert _installs(uploads) == []
    # an earlier install of the same meshes is kept
    _upload(client, [("deck.json", json.dumps(doc).encode()),
                     *meshes.items()], 200)
    (folder,) = _installs(uploads)
    _upload(client, files, 422)
    assert _installs(uploads) == [folder]
    assert {p.name for p in (uploads / folder).iterdir()} == set(meshes)
