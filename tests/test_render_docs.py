"""Phase 11: the doc renderer's honesty guards and the publishing script (no network)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("jinja2")
REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rd, pub = _load("render_docs"), _load("publish_hf")


@pytest.fixture
def fake_repo(tmp_path):
    (tmp_path / "docs/templates").mkdir(parents=True)
    res = tmp_path / "benchmarks/results"
    (res / "sub").mkdir(parents=True)
    (res / "a.json").write_text(json.dumps({"ppl": 2.5505, "f.json": {"n": [1, 9000]}}), "utf-8")
    (res / "sub/b.json").write_text(json.dumps({"rate": 0.65}), "utf-8")
    for t in rd.DOCS:
        (tmp_path / "docs/templates" / t).write_text(
            'PPL {{ m("a.ppl", ".2f") }}, {{ m("a.f.json.n.1", ",") }}, '
            '{{ m("sub/b.rate", "pct:.1f") }}\n', "utf-8")  # fmt: skip
    return tmp_path


def _render(repo, text):
    (repo / "docs/templates/x.j2").write_text(text, "utf-8")
    return rd.render("x.j2", repo / "docs/templates", repo / "benchmarks/results")


@pytest.mark.parametrize("key", ["a.nope", "missing.x", "a.f.json.n.7"])
def test_missing_key_errors(fake_repo, key):
    with pytest.raises(rd.RenderError, match=key):
        _render(fake_repo, '{{ m("' + key + '") }}')


@pytest.mark.parametrize("text", ["speed [TO MEASURE]", "about [ESTIMATE]", '{{ "{{" }} x }}'])
def test_placeholder_detection(fake_repo, text):
    with pytest.raises(rd.RenderError, match="placeholders"):
        _render(fake_repo, text)


@pytest.mark.parametrize("text", ["PPL 2.55", "98% agree", "1,827 cases"])
def test_hand_typed_numbers_are_rejected(fake_repo, text):
    with pytest.raises(rd.RenderError, match="typed into the template"):
        _render(fake_repo, text)
    assert "ok" in _render(fake_repo, f"ok `{text}` CDLA-Sharing-1.0, 100M, ADR-023")


def test_provenance_table_complete(fake_repo):
    out = _render(fake_repo, (fake_repo / "docs/templates/README.md.j2").read_text("utf-8"))
    assert out.startswith("PPL 2.55, 9,000, 65.0%")
    for row in ("| 2.55 | `a.ppl` |", "| 9,000 | `a.f.json.n.1` |", "| 65.0% | `sub/b.rate` |"):
        assert row in out


def test_check_mode_detects_drift(fake_repo):
    assert rd.main(["--check"], fake_repo) == 1  # nothing rendered yet
    assert rd.main([], fake_repo) == 0
    assert rd.main(["--check"], fake_repo) == 0
    f = fake_repo / "benchmarks/results/a.json"
    f.write_text(f.read_text("utf-8").replace("2.5505", "2.4"), "utf-8")
    assert rd.main(["--check"], fake_repo) == 1


@pytest.fixture
def release(tmp_path):
    hf, gguf, res = (tmp_path / d for d in ("hf", "gguf", "res"))
    for d in (hf, gguf, res):
        d.mkdir()
    for n in pub.HF_FILES:
        (hf / n).write_bytes(n.encode())
    for n in pub.EVAL_FILES:
        (res / n).write_text("{}\n", "utf-8", newline="\r\n")
    (gguf / "q.gguf").write_bytes(b"gguf")
    quant = {"files": {"Q8_0": {"path": "q.gguf", "sha256": pub.sha256(b"gguf")}}}
    (res / "quant_files.json").write_text(json.dumps(quant), "utf-8")
    (tmp_path / "card.md").write_text("card", "utf-8")
    args = ["--hf-dir", hf, "--gguf-dir", gguf, "--results-dir", res]
    return tmp_path, [str(a) for a in args + ["--card", tmp_path / "card.md"]]


class FakeApi:
    """Stores a commit the way the Hub reports it: weights as LFS, the rest as git blobs."""

    def __init__(self, corrupt=None):
        self.files, self.corrupt, self.private = {}, corrupt, None

    def create_repo(self, repo_id, private, exist_ok):
        self.private = private

    def create_commit(self, repo_id, ops, commit_message):
        for op in ops:
            src = op.path_or_fileobj
            self.files[op.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()
        return SimpleNamespace(oid="abc")

    def model_info(self, repo_id, revision, files_metadata):
        def sibling(n, d):
            d = b"other" if n == self.corrupt else d
            lfs = SimpleNamespace(sha256=pub.sha256(d)) if n.endswith(("gguf", "tensors")) else None
            return SimpleNamespace(rfilename=n, lfs=lfs, blob_id=pub.git_blob_id(d))

        return SimpleNamespace(siblings=[sibling(n, d) for n, d in self.files.items()])


def test_dry_run_lists_the_files_and_uploads_nothing(release, capsys):
    _, args = release
    assert pub.main(["--write-manifest", *args]) == 0
    capsys.readouterr()
    api = FakeApi()
    assert pub.main(["--repo-id", "u/m", "--dry-run", *args], api) == 0
    listed = {x.split()[-1] for x in capsys.readouterr().out.splitlines()[:-1]}
    want = {*pub.HF_FILES, "gguf/q.gguf", "README.md", *(f"eval/{n}" for n in pub.EVAL_FILES)}
    assert listed == want and not api.files


def test_publish_is_private_by_default_and_verified(release):
    _, args = release
    pub.main(["--write-manifest", *args])
    api = FakeApi()
    assert pub.main(["--repo-id", "u/m", *args], api) == 0
    assert api.private is True and api.files["eval/scaling.json"] == b"{}\n"
    for name in ("model.safetensors", "config.json"):
        with pytest.raises(RuntimeError, match=name):
            pub.main(["--repo-id", "u/m", *args], FakeApi(corrupt=name))


def test_stale_manifest_or_wrong_gguf_stops_the_release(release):
    root, args = release
    pub.main(["--write-manifest", *args])
    (root / "hf/config.json").write_text("changed", "utf-8")
    with pytest.raises(ValueError, match="out of date"):
        pub.main(["--repo-id", "u/m", "--dry-run", *args])
    (root / "gguf/q.gguf").write_bytes(b"bad")
    with pytest.raises(ValueError, match="quant_files"):
        pub.main(["--repo-id", "u/m", "--dry-run", *args])
