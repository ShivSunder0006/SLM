"""HubSync against a mocked HfApi (no network): upload, keep=2 pruning, best/, squash,
download of the highest COMPLETE step, queue-of-one semantics, retries, wait()."""

from __future__ import annotations

import fnmatch
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from huggingface_hub.errors import EntryNotFoundError  # noqa: E402

from edgelm.training.hub_sync import HubSync  # noqa: E402


class FakeApi:
    """In-memory model repo: ``files`` maps repo paths to bytes."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.calls: list[tuple] = []
        self.repo_exists = False
        self.fail_uploads = 0
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def create_repo(self, repo_id, private=None, exist_ok=False, repo_type=None):
        self.calls.append(("create_repo", repo_id, private, exist_ok))
        self.repo_exists = True

    def upload_folder(
        self,
        *,
        repo_id,
        folder_path,
        path_in_repo,
        repo_type=None,
        allow_patterns=None,
        commit_message=None,
    ):
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise ConnectionError("simulated upload failure")
        self.calls.append(("upload_folder", path_in_repo))
        for f in sorted(Path(folder_path).iterdir()):
            if allow_patterns and not any(fnmatch.fnmatch(f.name, p) for p in allow_patterns):
                continue
            self.files[f"{path_in_repo}/{f.name}"] = f.read_bytes()

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, repo_type=None):
        if not self.repo_exists:
            raise EntryNotFoundError("no such repo")
        paths = [p for p in self.files if p.startswith(f"{path_in_repo}/")]
        folders = {p.rsplit("/", 1)[0] for p in paths}
        return [SimpleNamespace(path=p) for p in sorted(folders | set(paths))]

    def delete_folder(self, path_in_repo, repo_id, repo_type=None, commit_message=None):
        self.calls.append(("delete_folder", path_in_repo))
        for p in [p for p in self.files if p.startswith(f"{path_in_repo}/")]:
            del self.files[p]

    def super_squash_history(self, repo_id, repo_type=None):
        self.calls.append(("super_squash_history",))

    def snapshot_download(self, *, repo_id, repo_type=None, allow_patterns=None, local_dir=None):
        self.calls.append(("snapshot_download", tuple(allow_patterns)))
        for p, data in self.files.items():
            if any(fnmatch.fnmatch(p, pat) for pat in allow_patterns):
                out = Path(local_dir) / p
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(data)


class FakeApiNoSquash(FakeApi):
    def __getattribute__(self, name):
        if name == "super_squash_history":
            raise AttributeError(name)
        return super().__getattribute__(name)


def make_ckpt(root: Path, step: int, complete: bool = True, is_best: bool = False) -> Path:
    d = root / f"step_{step}"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"weights%d" % step)
    (d / "train_state.pt").write_bytes(b"state%d" % step)
    (d / "meta.json").write_text(json.dumps({"step": step, "is_best": is_best}))
    if complete:
        (d / "COMPLETE").write_text(json.dumps({"step": step}))
    return d


def remote_steps(api: FakeApi) -> list[str]:
    return sorted({p.split("/")[1] for p in api.files if p.split("/")[1].startswith("step_")})


@pytest.fixture
def api():
    return FakeApi()


def test_upload_and_keep2_pruning(tmp_path, api):
    hub = HubSync("me/ckpt", keep=2, api=api, retry_wait_s=0)
    for s in (100, 200, 300, 400):
        hub.submit(make_ckpt(tmp_path, s))
        assert hub.wait(10)
    assert remote_steps(api) == ["step_300", "step_400"]
    assert ("create_repo", "me/ckpt", True, True) in api.calls
    deletes = [c[1] for c in api.calls if c[0] == "delete_folder"]
    assert deletes == ["ckpt/step_100", "ckpt/step_200"]
    assert sum(c[0] == "super_squash_history" for c in api.calls) == 4  # after every upload
    assert hub.uploaded == ["step_100", "step_200", "step_300", "step_400"]
    assert set(hub.upload_seconds) == set(hub.uploaded)
    assert all(v >= 0 for v in hub.upload_seconds.values())
    assert api.files["ckpt/step_400/COMPLETE"]
    hub.close(5)


def test_best_is_copied_and_never_pruned(tmp_path, api):
    hub = HubSync("me/ckpt", keep=1, api=api, retry_wait_s=0)
    hub.submit(make_ckpt(tmp_path, 1, is_best=True))
    hub.wait(10)
    hub.submit(make_ckpt(tmp_path, 2))
    hub.wait(10)
    assert remote_steps(api) == ["step_2"]
    assert api.files["ckpt/best/model.safetensors"] == b"weights1"
    assert "ckpt/best/train_state.pt" not in api.files  # weights + config + meta only
    hub.close(5)


def test_download_latest_picks_highest_complete(tmp_path, api):
    hub = HubSync("me/ckpt", keep=5, api=api, retry_wait_s=0)
    for s in (1, 2):
        hub.submit(make_ckpt(tmp_path / "src", s))
        hub.wait(10)
    # an incomplete newer folder on the remote must be ignored
    api.files["ckpt/step_3/model.safetensors"] = b"partial"
    got = hub.download_latest(tmp_path / "dest")
    assert got == tmp_path / "dest" / "step_2"
    assert (got / "COMPLETE").is_file() and (got / "model.safetensors").read_bytes() == b"weights2"
    assert not any(p.name.startswith(".hub_download") for p in (tmp_path / "dest").iterdir())
    hub.close(5)


def test_download_latest_none_without_repo(tmp_path, api):
    hub = HubSync("me/ckpt", api=api)
    assert hub.download_latest(tmp_path) is None
    api.repo_exists = True
    assert hub.download_latest(tmp_path) is None  # repo exists, no checkpoints yet
    hub.close(5)


def test_wait_joins_and_newer_submit_replaces_pending(tmp_path, api):
    api.gate = threading.Event()
    hub = HubSync("me/ckpt", keep=5, api=api, retry_wait_s=0)
    a, b, c = (make_ckpt(tmp_path, s) for s in (1, 2, 3))
    hub.submit(a)
    assert api.started.wait(5)  # a is uploading (blocked on the gate)
    hub.submit(b)
    hub.submit(c)  # replaces b, which never started
    assert hub.in_flight == {"step_1", "step_3"}
    assert hub.wait(timeout=0.2) is False
    api.gate.set()
    assert hub.wait(10) is True
    assert hub.uploaded == ["step_1", "step_3"]
    assert hub.in_flight == set()
    hub.close(5)


def test_upload_errors_are_retried_and_never_raised(tmp_path, api):
    api.fail_uploads = 1
    hub = HubSync("me/ckpt", api=api, max_retries=3, retry_wait_s=0)
    hub.submit(make_ckpt(tmp_path, 7))
    assert hub.wait(10)
    assert hub.uploaded == ["step_7"] and len(hub.errors) == 1
    api.fail_uploads = 5
    hub.submit(make_ckpt(tmp_path, 8))
    assert hub.wait(10)  # gave up after 3 attempts, still no exception
    assert hub.uploaded == ["step_7"] and len(hub.errors) == 4
    hub.close(5)


def test_missing_squash_warns(tmp_path):
    api = FakeApiNoSquash()
    hub = HubSync("me/ckpt", api=api, retry_wait_s=0)
    with pytest.warns(UserWarning, match="super_squash_history"):
        hub._upload(make_ckpt(tmp_path, 1))
    assert remote_steps(api) == ["step_1"]
    hub.close(5)


def test_incomplete_local_checkpoint_is_not_uploaded(tmp_path, api):
    hub = HubSync("me/ckpt", api=api, max_retries=1, retry_wait_s=0)
    hub.submit(make_ckpt(tmp_path, 1, complete=False))
    hub.wait(10)
    assert hub.uploaded == [] and "not a complete checkpoint" in hub.errors[0]
    hub.close(5)
