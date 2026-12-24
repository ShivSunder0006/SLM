"""Background checkpoint upload to a private HF Hub repo (rank 0 only).

- ``submit(path)`` never blocks: one worker thread uploads, and the queue holds one item, so a
  newer submit replaces a pending (not yet started) one.
- Each upload is a single ``upload_folder`` commit to ``ckpt/step_<N>/``, so a remote
  checkpoint is either fully there or absent. A checkpoint whose ``meta.json`` says
  ``is_best`` also has its weights copied to ``ckpt/best/``.
- After each upload, remote ``step_*`` folders beyond the newest ``keep`` are deleted
  (``best/`` is never touched) and ``HfApi.super_squash_history`` frees their storage, if the
  installed ``huggingface_hub`` has it. Otherwise a warning says storage will grow.
- Upload errors are retried, then logged; they never reach the training loop.
- Every network call goes through ``self.api`` (an ``HfApi`` by default) so tests can mock it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
import warnings
from pathlib import Path
from typing import Any

from edgelm.training.checkpoint import COMPLETE, CONFIG_FILE, META_FILE, MODEL_FILE, is_complete

try:
    from huggingface_hub import errors as _hf_errors
except ImportError:  # pragma: no cover - older huggingface_hub
    from huggingface_hub import utils as _hf_errors  # type: ignore[no-redef]

_NOT_FOUND: tuple[type[BaseException], ...] = tuple(
    c
    for c in (
        getattr(_hf_errors, "RepositoryNotFoundError", None),
        getattr(_hf_errors, "EntryNotFoundError", None),
        getattr(_hf_errors, "RemoteEntryNotFoundError", None),
    )
    if c is not None
)

__all__ = ["HubSync"]

log = logging.getLogger("edgelm.hub")


class HubSync:
    def __init__(
        self,
        repo_id: str,
        token: str | None = None,
        keep: int = 2,
        *,
        api: Any = None,
        prefix: str = "ckpt",
        max_retries: int = 3,
        retry_wait_s: float = 10.0,
    ) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.api = api
        self.repo_id = repo_id
        self.token = token
        self.keep = max(1, int(keep))
        self.prefix = prefix.strip("/")
        self.max_retries = max(1, int(max_retries))
        self.retry_wait_s = retry_wait_s
        self.uploaded: list[str] = []
        self.errors: list[str] = []
        self.upload_seconds: dict[str, float] = {}  # checkpoint name -> upload_folder wall time
        self._repo_ready = False
        self._warned_no_squash = False
        self._cond = threading.Condition()
        self._pending: Path | None = None
        self._busy: Path | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="edgelm-hub-sync", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ public API

    def ensure_repo(self) -> None:
        """Create the private model repo if it does not exist (raises on auth errors)."""
        if not self._repo_ready:
            self.api.create_repo(self.repo_id, private=True, exist_ok=True, repo_type="model")
            self._repo_ready = True

    def submit(self, path: Path) -> None:
        """Queue ``path`` for upload, replacing any pending (not started) upload."""
        with self._cond:
            if self._closed:
                raise RuntimeError("HubSync is closed")
            if self._pending is not None:
                log.info(
                    "hub: %s replaced by %s before upload", self._pending.name, Path(path).name
                )
            self._pending = Path(path)
            self._cond.notify_all()

    @property
    def in_flight(self) -> set[str]:
        """Names of checkpoint dirs that are pending or uploading (do not prune these)."""
        with self._cond:
            return {p.name for p in (self._pending, self._busy) if p is not None}

    def wait(self, timeout: float | None = None) -> bool:
        """Block until nothing is pending or uploading. False on timeout."""
        with self._cond:
            return self._cond.wait_for(
                lambda: self._pending is None and self._busy is None, timeout=timeout
            )

    def close(self, timeout: float | None = None) -> bool:
        done = self.wait(timeout)
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout)
        return done

    def remote_steps(self) -> dict[int, bool]:
        """``{step: has COMPLETE}`` for every remote ``<prefix>/step_<N>`` folder."""
        try:
            entries = list(
                self.api.list_repo_tree(
                    self.repo_id, path_in_repo=self.prefix, recursive=True, repo_type="model"
                )
            )
        except _NOT_FOUND:
            return {}
        pat = re.compile(rf"^{re.escape(self.prefix)}/step_(\d+)(?:/(.*))?$")
        steps: dict[int, bool] = {}
        for entry in entries:
            m = pat.match(entry.path)
            if not m:
                continue
            n = int(m.group(1))
            steps[n] = steps.get(n, False) or m.group(2) == COMPLETE
        return steps

    def download_latest(self, dest: Path) -> Path | None:
        """Download the highest complete remote checkpoint to ``dest/step_<N>``; None if none.

        A missing repo or folder means "no checkpoint"; any other error propagates, so a
        network failure can never silently turn a resume into a fresh start.
        """
        complete = sorted(s for s, ok in self.remote_steps().items() if ok)
        if not complete:
            return None
        name = f"step_{complete[-1]}"
        dest = Path(dest)
        target = dest / name
        if is_complete(target):
            return target
        dest.mkdir(parents=True, exist_ok=True)
        staging = dest / f".hub_download_{name}"
        shutil.rmtree(staging, ignore_errors=True)
        self._snapshot_download(allow_patterns=[f"{self.prefix}/{name}/*"], local_dir=staging)
        src = staging / self.prefix / name
        if not (src / COMPLETE).is_file():
            raise RuntimeError(f"downloaded {name} from {self.repo_id} has no {COMPLETE}")
        if target.exists():
            shutil.rmtree(target)
        os.replace(src, target)
        shutil.rmtree(staging, ignore_errors=True)
        return target

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending is not None or self._closed)
                if self._pending is None:
                    return
                path, self._pending = self._pending, None
                self._busy = path
            try:
                self._upload_with_retries(path)
            finally:
                with self._cond:
                    self._busy = None
                    self._cond.notify_all()

    def _upload_with_retries(self, path: Path) -> None:
        for attempt in range(1, self.max_retries + 1):
            try:
                self._upload(path)
                return
            except Exception as exc:  # never let an upload error kill training
                msg = f"{path.name}: attempt {attempt}/{self.max_retries} failed: {exc!r}"
                self.errors.append(msg)
                log.warning("hub upload %s", msg)
                if attempt < self.max_retries:
                    time.sleep(self.retry_wait_s * 2 ** (attempt - 1))

    def _upload(self, path: Path) -> None:
        if not is_complete(path):
            raise FileNotFoundError(f"{path} is not a complete checkpoint")
        self.ensure_repo()
        t0 = time.perf_counter()
        self.api.upload_folder(
            repo_id=self.repo_id,
            folder_path=str(path),
            path_in_repo=f"{self.prefix}/{path.name}",
            repo_type="model",
            commit_message=f"checkpoint {path.name}",
        )
        self.upload_seconds[path.name] = round(time.perf_counter() - t0, 3)
        meta_path = path / META_FILE
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        if meta.get("is_best"):
            self.api.upload_folder(
                repo_id=self.repo_id,
                folder_path=str(path),
                path_in_repo=f"{self.prefix}/best",
                repo_type="model",
                allow_patterns=[MODEL_FILE, CONFIG_FILE, META_FILE],
                commit_message=f"best <- {path.name}",
            )
        self.uploaded.append(path.name)
        log.info("hub: uploaded %s in %.1f s", path.name, self.upload_seconds[path.name])
        self._prune_remote()

    def _prune_remote(self) -> None:
        steps = self.remote_steps()
        complete = sorted(s for s, ok in steps.items() if ok)
        keep = set(complete[-self.keep :])
        newest = max(keep) if keep else -1
        for s in sorted(steps):
            # Delete old complete folders, and incomplete ones older than what we keep.
            if s not in keep and (steps[s] or s < newest):
                self.api.delete_folder(
                    f"{self.prefix}/step_{s}",
                    self.repo_id,
                    repo_type="model",
                    commit_message=f"prune step_{s}",
                )
        if hasattr(self.api, "super_squash_history"):
            self.api.super_squash_history(repo_id=self.repo_id, repo_type="model")
        elif not self._warned_no_squash:
            self._warned_no_squash = True
            msg = (
                "huggingface_hub has no HfApi.super_squash_history: deleted checkpoints stay in "
                "the repo history and storage grows. Delete the private repo after release."
            )
            warnings.warn(msg, stacklevel=2)
            log.warning(msg)

    def _snapshot_download(self, **kwargs: Any) -> None:
        fn = getattr(self.api, "snapshot_download", None)
        if fn is None:  # older huggingface_hub: module-level function only
            from huggingface_hub import snapshot_download

            snapshot_download(self.repo_id, repo_type="model", token=self.token, **kwargs)
        else:
            fn(repo_id=self.repo_id, repo_type="model", **kwargs)
