"""The product's own embedding model for CI's real-embedder job (D129; WI-0.5).

    python tests/ci_embedder.py fetch

CI loads ``google/embeddinggemma-300m``, the product default, on CPU at the
revision pinned below. The Hugging Face token is a GitHub Actions secret that an
earlier step writes to the file named by ``HF_TOKEN_FILE``. This script reads it,
downloads the pinned revision into ``HF_HOME`` and deletes the file. ``HF_HOME``
lies under the runner's temporary directory: no CI cache or artefact holds the
weights, which are gated under the Gemma licence.

GitHub passes no secrets to pull requests from forks. On such a run a missing
token is a skip (exit 0, ``fetched=false``); on any other run it is a failure, so
a lost secret turns CI red instead of skipping the real model quietly.

A download by commit writes no ``refs/main``. The product's loader asks for
``main``, so the script points ``main`` at the pinned commit in this cache only.
The tests then run with ``HF_HUB_OFFLINE=1`` and load exactly these files.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL = "google/embeddinggemma-300m"
REVISION = "57c266a740f537b4dc058e1b0cda161fd15afa75"  # pragma: allowlist secret (a public commit)
# The model card's notebook is not part of the model.
IGNORE_PATTERNS = ("*.ipynb",)

FETCH, SKIP, FAIL = "fetch", "skip", "fail"


def is_fork_pull_request(event_name: str, head_repo: str, repository: str) -> bool:
    """A pull request whose head lives in another repository gets no secrets."""
    return event_name.startswith("pull_request") and head_repo != repository


def decide(*, token_present: bool, fork_pull_request: bool) -> str:
    """Fetch with a token; without one, skip on a fork's pull request, else fail."""
    if token_present:
        return FETCH
    return SKIP if fork_pull_request else FAIL


def read_token(path: Path | None) -> str | None:
    """The token from its file; ``None`` when the file is absent or blank."""
    if path is None or not path.is_file():
        return None
    token = path.read_text(encoding="utf-8").strip()
    return token or None


def repo_cache(hf_home: Path) -> Path:
    """The model's folder in the Hugging Face hub cache under *hf_home*."""
    return hf_home / "hub" / ("models--" + MODEL.replace("/", "--"))


def pin_main(hf_home: Path, revision: str = REVISION) -> None:
    """Point the cache's ``main`` at *revision*, whose snapshot must be present."""
    cache = repo_cache(hf_home)
    if not (cache / "snapshots" / revision).is_dir():
        raise FileNotFoundError(f"no snapshot of {MODEL} at {revision} in {cache}")
    refs = cache / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(revision, encoding="utf-8")


def cached_main(hf_home: Path) -> str | None:
    """The commit the cache's ``main`` names, or ``None``."""
    ref = repo_cache(hf_home) / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def _write_output(name: str, value: str) -> None:
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"{name}={value}\n")


def fetch() -> int:
    token_file = os.environ.get("HF_TOKEN_FILE")
    token_path = Path(token_file) if token_file else None
    fork = is_fork_pull_request(
        os.environ.get("EVENT_NAME", ""),
        os.environ.get("HEAD_REPO", ""),
        os.environ.get("REPOSITORY", ""),
    )
    try:
        token = read_token(token_path)
        verdict = decide(token_present=token is not None, fork_pull_request=fork)
        if verdict == SKIP:
            print("No Hugging Face token on a fork's pull request: the real model is skipped.")
            _write_output("fetched", "false")
            return 0
        if verdict == FAIL:
            print(
                "error: no Hugging Face token (the HF_TOKEN Actions secret is missing or "
                "empty). Only a fork's pull request may skip the real model.",
                file=sys.stderr,
            )
            return 1
        hf_home = Path(os.environ["HF_HOME"])
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL,
            revision=REVISION,
            cache_dir=hf_home / "hub",
            token=token,
            ignore_patterns=list(IGNORE_PATTERNS),
        )
        pin_main(hf_home)
    finally:
        if token_path is not None:
            token_path.unlink(missing_ok=True)
    print(f"Fetched {MODEL} at {REVISION}.")
    _write_output("fetched", "true")
    return 0


def main(argv: list[str]) -> int:
    if argv[1:] != ["fetch"]:
        print("usage: python tests/ci_embedder.py fetch", file=sys.stderr)
        return 2
    return fetch()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
