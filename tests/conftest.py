import pathlib

import pytest

from agentic_rag.config import Settings
from agentic_rag.factory import build_service
from agentic_rag.vectorstore import MemoryStore

SAMPLES = pathlib.Path(__file__).resolve().parents[1] / "data" / "samples"


def make_settings(**kw) -> Settings:
    base = dict(demo_mode=True, database_url="sqlite:///:memory:", _env_file=None)
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def settings():
    return make_settings()


@pytest.fixture
def service(settings):
    svc = build_service(settings, store=MemoryStore())
    svc.load_samples(SAMPLES)
    return svc
