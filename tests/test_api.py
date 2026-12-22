import math

import pytest
from fastapi.testclient import TestClient

from src.api import app

GOOD = {"DrivAge": 45, "BonusMalus": 50, "VehPower": 6, "VehAge": 2, "Density": 800,
        "Area": "C", "VehBrand": "B12", "VehGas": "Diesel", "Region": "R24"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # with — чтобы отработал lifespan (загрузка ONNX-модели)
        yield c


def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert "version" in body


def test_predict_response_shape(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    res = body["result"]
    assert body["model"]["key"] == "cann"                       # по умолчанию — итоговая модель
    assert 0 < res["frequency"] < 2
    assert 0 <= res["risk"]["score"] <= 100 and res["risk"]["definition"]
    assert res["premium"]["low"] <= res["premium"]["estimate"] <= res["premium"]["high"]
    assert len(res["members_frequency"]) == 3
    assert res["frequency"] == pytest.approx(sum(res["members_frequency"]) / 3, rel=1e-3)
    assert res["frequency"] == pytest.approx(res["cann"]["formula"] * res["cann"]["correction"], rel=1e-3)
    assert sum(res["claims_probability"].values()) == pytest.approx(1, abs=1e-3)
    assert body["model"]["runtime"].startswith("ONNX Runtime")
    assert res["summary"] and res["factors"]


@pytest.mark.parametrize("model", ["glm", "mlp", "catboost", "cann"])
def test_every_model_and_comparison(client, model):
    res = client.post(f"/predict?model={model}", json={**GOOD, "DrivAge": 72, "BonusMalus": 62}).json()["result"]
    assert set(res["compare"]) == {"glm", "mlp", "catboost", "cann"}
    assert res["compare"][model] == pytest.approx(res["frequency"], rel=1e-4)
    top = res["factors"][0]
    assert top["feature"] == "BonusMalus" and top["ratio"] > 1      # BM 62 — главный фактор повышения
    assert ("cann" in res) == (model == "cann")


def test_formula_factors_multiply_exactly(client):
    """У тарифной формулы множители признаков перемножаются ровно в отношение к типичному полису."""
    res = client.post("/predict?model=glm", json={**GOOD, "DrivAge": 20, "BonusMalus": 100}).json()["result"]
    assert math.prod(f["ratio"] for f in res["factors"]) == pytest.approx(res["typical"]["ratio"], rel=1e-3)


def test_unknown_model_rejected(client):
    r = client.post("/predict?model=xgboost", json=GOOD)
    assert r.status_code == 422 and any("модель" in e for e in r.json()["errors"])


@pytest.mark.parametrize("patch, word", [
    ({"DrivAge": 150}, "Возраст водителя"),
    ({"BonusMalus": 10}, "Бонус-малус"),
    ({"Density": "много"}, "нужно число"),
    ({"Region": "R99"}, "Регион"),
    ({"VehGas": "Electric"}, "Топливо"),
])
def test_invalid_input_rejected_with_message(client, patch, word):
    r = client.post("/predict", json={**GOOD, **patch})
    assert r.status_code == 422
    assert any(word in e for e in r.json()["errors"])


def test_missing_field_and_broken_body(client):
    bad = dict(GOOD); bad.pop("DrivAge")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422 and any("не заполнено" in e for e in r.json()["errors"])
    r = client.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    r = client.post("/predict")
    assert r.status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"policies": [GOOD, {**GOOD, "DrivAge": 20, "BonusMalus": 100}]})
    assert r.status_code == 200 and r.json()["n"] == 2
    assert r.json()["results"][1]["frequency"] > r.json()["results"][0]["frequency"]


def test_web_page_and_meta(client):
    r = client.get("/")
    assert r.status_code == 200 and "Скоринг риска" in r.text
    for path in ("/", "/static/style.css", "/static/app.js"):    # без этого браузер берёт старые стили из кэша
        assert client.get(path).headers["cache-control"] == "no-cache"
    meta = client.get("/api/meta").json()
    assert {"Area", "VehBrand", "VehGas", "Region"} <= set(meta["categories"])
    assert [m["key"] for m in meta["models"]] == ["glm", "mlp", "catboost", "cann"]
    assert len(meta["examples"]) >= 6 and any("fact" in e for e in meta["examples"])
    for e in meta["examples"]:                                   # все готовые случаи проходят проверку
        assert client.post("/predict", json=e["policy"]).status_code == 200


def test_compare_tab_data(client):
    """Вкладка «Сравнение моделей»: описания, метрики четырёх моделей и проверка по факту на test."""
    meta = client.get("/api/meta").json()
    assert all(m["about"] and m["specs"] and m["test"]["d2"] > 0 for m in meta["models"])
    assert all(e["why"] for e in meta["examples"])
    d2 = {m["key"]: m["test"]["d2"] for m in meta["models"]}
    assert d2["cann"] > d2["mlp"] > d2["glm"]
    case = next(e["policy"] for e in meta["examples"] if e["policy"]["BonusMalus"] == 62)
    res = client.post("/predict?model=cann", json=case).json()["result"]
    assert min(res["reliability"][f"expected_{k}"] for k in ("glm", "catboost", "cann")) > 0
    assert res["cann"]["driver"]["feature"] == "BonusMalus"        # поправку сети вызвал бонус-малус
