"""批次二十六：演示前端挂载（/app）与 /health 档位键（ADR-020 可视化）。"""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_has_channel_tiers():
    """/health 新增三通道档位键（原 status 键保留，向后兼容）"""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] in ("cloud", "local")
    assert body["embed_provider"] in ("cloud", "local")
    assert body["rerank_engine"] in ("api", "local", "auto")


def test_demo_page_served():
    """/app/ 返回演示页（StaticFiles html=True → index.html）"""
    resp = client.get("/app/")
    assert resp.status_code == 200
    assert "DocMind" in resp.text


def test_demo_assets_served():
    """静态资源可达（app.js / style.css）"""
    assert client.get("/app/app.js").status_code == 200
    assert client.get("/app/style.css").status_code == 200
