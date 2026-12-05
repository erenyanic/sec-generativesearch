"""CI's real-embedder fetch: the fork skip, the fail-closed secret, the pin (D129; WI-0.5).

``tests/ci_embedder.py`` runs in CI's ``embedder`` job before the real-model tests.
These tests drive it with a fake download: no network and no real token.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

_HELPER = Path(__file__).resolve().parents[1] / "ci_embedder.py"
_TOKEN = "hf_FAKETOKENFORTESTSONLY0123456789"  # pragma: allowlist secret

pytestmark = pytest.mark.decision("D129")


@pytest.fixture(scope="module")
def helper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_embedder", _HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeHub:
    """Stands in for ``huggingface_hub``: records the call, writes a snapshot."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def snapshot_download(self, repo_id: str, **kwargs: Any) -> str:
        self.calls.append({"repo_id": repo_id, **kwargs})
        folder = Path(kwargs["cache_dir"]) / ("models--" + repo_id.replace("/", "--"))
        snapshot = folder / "snapshots" / kwargs["revision"]
        snapshot.mkdir(parents=True)
        return str(snapshot)


@pytest.fixture
def run(helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    hub = _FakeHub()
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            **{
                "snapshot_download": hub.snapshot_download,
            }
        ),
    )
    hf_home = tmp_path / "hf-home"
    output = tmp_path / "github-output"
    token_file = tmp_path / "hf-token"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("HF_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("REPOSITORY", "owner/repo")

    def _run(*, token: str | None, event: str, head_repo: str = "") -> SimpleNamespace:
        if token is not None:
            token_file.write_text(token, encoding="utf-8")
        monkeypatch.setenv("EVENT_NAME", event)
        monkeypatch.setenv("HEAD_REPO", head_repo)
        code = helper.main(["ci_embedder.py", "fetch"])
        return SimpleNamespace(
            code=code,
            output=output.read_text(encoding="utf-8") if output.exists() else "",
            hub=hub,
            hf_home=hf_home,
            token_file=token_file,
        )

    return _run


@pytest.mark.parametrize(
    ("token", "fork", "verdict"),
    [(True, False, "fetch"), (True, True, "fetch"), (False, True, "skip"), (False, False, "fail")],
)
def test_the_decision_table(helper: ModuleType, token: bool, fork: bool, verdict: str) -> None:
    assert helper.decide(token_present=token, fork_pull_request=fork) == verdict


def test_only_a_pull_request_from_another_repository_is_a_fork(helper: ModuleType) -> None:
    fork = helper.is_fork_pull_request
    assert fork("pull_request", "someone/repo", "owner/repo")
    assert not fork("pull_request", "owner/repo", "owner/repo")
    assert not fork("push", "", "owner/repo")


@pytest.mark.security
def test_a_missing_secret_on_a_fork_skips_not_fails(run: Any, capsys: Any) -> None:
    result = run(token=None, event="pull_request", head_repo="someone/repo")
    assert result.code == 0
    assert result.output == "fetched=false\n"
    assert result.hub.calls == []


@pytest.mark.security
@pytest.mark.parametrize("token", [None, "", "  \n"])
def test_a_missing_or_empty_secret_on_a_push_fails(run: Any, token: str | None) -> None:
    # An empty Actions secret arrives as an empty file. A skip here would be a
    # false green: CI would pass without ever loading the model.
    result = run(token=token, event="push")
    assert result.code == 1
    assert "fetched=" not in result.output
    assert result.hub.calls == []


@pytest.mark.security
def test_a_missing_secret_on_the_repositorys_own_pull_request_fails(run: Any) -> None:
    assert run(token=None, event="pull_request", head_repo="owner/repo").code == 1


@pytest.mark.security
def test_the_fetch_downloads_the_pin_and_deletes_the_token_file(
    run: Any, helper: ModuleType, capsys: Any
) -> None:
    result = run(token=_TOKEN + "\n", event="push")
    assert result.code == 0
    assert result.output == "fetched=true\n"
    (call,) = result.hub.calls
    assert call["repo_id"] == helper.MODEL == "google/embeddinggemma-300m"
    assert call["revision"] == helper.REVISION
    assert call["token"] == _TOKEN
    assert Path(call["cache_dir"]) == result.hf_home / "hub"
    assert "*.ipynb" in call["ignore_patterns"]
    assert not result.token_file.exists(), "the token file must not outlive the download"
    captured = capsys.readouterr()
    assert _TOKEN[-8:] not in captured.out + captured.err


@pytest.mark.security
def test_the_token_file_is_deleted_when_the_download_fails(
    helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> str:
        raise OSError("network down")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=broken))
    token_file = tmp_path / "hf-token"
    token_file.write_text(_TOKEN, encoding="utf-8")
    monkeypatch.setenv("HF_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    monkeypatch.setenv("EVENT_NAME", "push")
    with pytest.raises(OSError, match="network down"):
        helper.fetch()
    assert not token_file.exists()


def test_main_points_at_the_pinned_snapshot(run: Any, helper: ModuleType) -> None:
    # The product's loader asks for `main`; offline, the cache's main must name the pin.
    result = run(token=_TOKEN, event="push")
    assert helper.cached_main(result.hf_home) == helper.REVISION


def test_main_is_not_pinned_to_a_missing_snapshot(helper: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        helper.pin_main(tmp_path)
    assert helper.cached_main(tmp_path) is None


def test_the_pin_is_a_full_commit(helper: ModuleType) -> None:
    assert len(helper.REVISION) == 40 and int(helper.REVISION, 16) >= 0


def test_the_helper_refuses_unknown_arguments(helper: ModuleType) -> None:
    assert helper.main(["ci_embedder.py"]) == 2
    assert helper.main(["ci_embedder.py", "download"]) == 2
