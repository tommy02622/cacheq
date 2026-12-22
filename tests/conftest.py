import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.corpus import load_chunks  # noqa: E402
from rag.generate import Answerer  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402


@pytest.fixture(scope="session")
def chunks():
    return load_chunks()


@pytest.fixture(scope="session")
def retriever(chunks):
    return Retriever(chunks)


@pytest.fixture(scope="session")
def answerer(retriever):
    # No API key: tests exercise the key-free extractive fallback path.
    return Answerer(retriever, gemini_api_key="")
