import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app_task1 import app, resources, API_KEY

HEADERS = {"X-API-Key": API_KEY}

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

# 1. Health & Auth (200 & 401)
def test_health_and_auth(client):
    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 401

# 2. Upload Valid File & Search (201 & 200)
def test_upload_and_search(client):
    content = b"Economy flights allowed for business travel.\n\nHotel limit is 150 dollars per night."
    res = client.post("/documents", headers=HEADERS, files={"file": ("travel.txt", content, "text/plain")})
    assert res.status_code == 201
    assert res.json()["chunks_indexed"] == 2

    s_res = client.post("/search", headers=HEADERS, json={"query": "hotel limit", "source": "travel.txt"})
    assert s_res.status_code == 200
    assert len(s_res.json()["results"]) >= 1

# 3. Unsupported File Type (415)
def test_unsupported_type(client):
    res = client.post("/documents", headers=HEADERS, files={"file": ("virus.exe", b"123", "application/octet-stream")})
    assert res.status_code == 415

# 4. Empty File (400)
def test_empty_file(client):
    res = client.post("/documents", headers=HEADERS, files={"file": ("empty.txt", b"", "text/plain")})
    assert res.status_code == 400

# 5. Delete Document & Not Found (200 & 404)
def test_delete_document(client):
    assert client.delete("/documents/travel.txt", headers=HEADERS).status_code == 200
    assert client.delete("/documents/travel.txt", headers=HEADERS).status_code == 404

# 6. Storage Failure (503) & Bonus Batch Search (200)
def test_storage_failure_and_batch(client):
    b_res = client.post("/search/batch", headers=HEADERS, json={"queries": ["annual leave", "API keys"], "top_k": 2})
    assert b_res.status_code == 200
    assert len(b_res.json()["batch_results"]) == 2

    saved = resources.pop("collection")
    try:
        assert client.post("/search", headers=HEADERS, json={"query": "leave"}).status_code == 503
    finally:
        resources["collection"] = saved

# 7. Latency Benchmark over 20 Searches (p50 & p95)
def test_latency_20_searches(client):
    queries = [f"annual leave and security policy query {i}" for i in range(20)]
    times = []
    for q in queries:
        t0 = time.perf_counter()
        res = client.post("/search", headers=HEADERS, json={"query": q, "top_k": 5})
        times.append((time.perf_counter() - t0) * 1000)
        assert res.status_code == 200

    p50, p95 = np.percentile(times, 50), np.percentile(times, 95)
    print(f"\n[Latency - 20 Searches] p50: {p50:.2f} ms | p95: {p95:.2f} ms")
    assert p50 > 0
