import pytest
from fastapi.testclient import TestClient

from pm_engine.api.main import ENGINE, app

client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def _fresh_engine():
    ENGINE.frame = None
    ENGINE.models = {}
    yield


def test_state_requires_ingest():
    assert client.post("/models/causal/fit").status_code == 409


def test_end_to_end_flow():
    r = client.post("/ingest/synthetic", json={"n_projects": 6, "n_months": 12, "seed": 1})
    assert r.status_code == 200 and r.json()["rows"] == 72

    r = client.post("/models/causal/fit")
    assert r.json()["paradigm"] == "causal"

    r = client.post("/models/causal/intervene", json={"interventions": {"maturity_social": {"5": 1.0}}})
    body = r.json()
    assert r.status_code == 200 and "narrative" in body and "intervened" in body

    r = client.post(
        "/causal/evidence",
        json={"project_id": "P01", "trace_lines": ["2024-03-01T10:00:00 | chat | bob | working in silos"]},
    )
    assert r.status_code == 200 and "posterior" in r.json()

    r = client.post("/models/supervised/fit")
    assert r.status_code == 200
    r = client.post("/models/supervised/intervene", json={"interventions": {"maturity_social": {"5": 1.0}}})
    assert r.status_code == 422  # correlational refusal, by contract

    assert len(client.get("/audit/history").json()) >= 3
