"""The real embedder with the product's own model, on CPU (D129; WI-0.5).

Every other local-embedder test injects a stub loader. These load
``google/embeddinggemma-300m`` through the factory and the production loader, at
the revision ``tests/ci_embedder.py`` pins, and embed real text.

They run where ``SEC_GS_TEST_REAL_EMBEDDER=1``: CI's embedder job sets it after
fetching the model, with ``HF_HUB_OFFLINE=1``. With the flag set, a missing or
wrong model fails; it is never a skip, so a lost secret cannot turn green.
Without the flag (the main test job, a fork's pull request, a local run) they
skip. Running one locally needs the pinned snapshot in ``HF_HOME``.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from sec_generative_search.config.settings import EmbeddingSettings
from sec_generative_search.providers.factory import build_embedder
from sec_generative_search.providers.local import LocalEmbeddingProvider

pytestmark = pytest.mark.decision("D129")

_FLAG = "SEC_GS_TEST_REAL_EMBEDDER"
_HELPER = Path(__file__).resolve().parents[1] / "ci_embedder.py"


def _load_helper() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_embedder", _HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ci_embedder = _load_helper()


def _requested() -> bool:
    return os.environ.get(_FLAG) == "1"


def test_ci_loads_the_product_default_model() -> None:
    # The pin follows the product: when the default model changes, CI's model changes.
    assert EmbeddingSettings.model_fields["model_name"].default == ci_embedder.MODEL


@pytest.fixture(scope="module")
def embedder() -> Iterator[LocalEmbeddingProvider]:
    if not _requested():
        pytest.skip(f"the real model loads only in CI's embedder job ({_FLAG}=1)")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        pytest.fail("the real-embedder tests run offline (HF_HUB_OFFLINE=1)")
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        pytest.fail("HF_HOME must name the cache that tests/ci_embedder.py filled")
    revision = ci_embedder.cached_main(Path(hf_home))
    if revision != ci_embedder.REVISION:
        pytest.fail(f"the cache's main is {revision!r}, not the pinned {ci_embedder.REVISION}")

    # Through the factory with the product's settings, as the API builds it; CPU is
    # explicit (CI has no GPU), and offline loading needs no token.
    settings = EmbeddingSettings(provider="local", device="cpu")
    provider = build_embedder(settings, api_key_resolver=lambda _name: None)
    assert isinstance(provider, LocalEmbeddingProvider)
    provider.warm_up()
    yield provider


def _cosine(a: object, b: object) -> float:
    import numpy as np

    left, right = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))


def test_the_default_model_loads_on_cpu(embedder: LocalEmbeddingProvider) -> None:
    assert embedder.is_loaded
    assert embedder.get_dimension() == 768


def test_embeddings_have_the_stamped_shape_and_are_finite(
    embedder: LocalEmbeddingProvider,
) -> None:
    import numpy as np

    query = embedder.embed_query("What was the company's total revenue for the fiscal year?")
    documents = embedder.embed_texts(
        [
            "Total net revenue for fiscal 2024 increased 12% to $4.2 billion.",
            "Item 1A. Risk Factors",
        ]
    )
    assert query.shape == (768,) and query.dtype == np.float32
    assert documents.shape == (2, 768) and documents.dtype == np.float32
    assert np.isfinite(query).all() and np.isfinite(documents).all()
    assert np.linalg.norm(query) > 0


def test_the_same_text_embeds_the_same(embedder: LocalEmbeddingProvider) -> None:
    import numpy as np

    text = "The registrant's principal executive offices are located in Austin, Texas."
    first, second = embedder.embed_texts([text, text])
    assert np.allclose(first, second, atol=1e-5)


def test_a_related_passage_scores_above_an_unrelated_one(
    embedder: LocalEmbeddingProvider,
) -> None:
    # Real weights, not a stand-in: the model separates a relevant filing passage
    # from an unrelated one.
    query = embedder.embed_query("How much did revenue grow this year?")
    related, unrelated = embedder.embed_texts(
        [
            "Total net revenue for fiscal 2024 increased 12% to $4.2 billion, "
            "driven by higher subscription sales.",
            "The board approved a new lease for office space in Denver, Colorado.",
        ]
    )
    assert _cosine(query, related) > _cosine(query, unrelated)
