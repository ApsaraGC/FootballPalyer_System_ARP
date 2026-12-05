
import pytest

from backend.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


def valid_player_data():
    return {
        "age": 24,
        "potential": 88,
        "value_eur": 50000000,
        "wage_eur": 100000,
        "pace": 85,
        "shooting": 80,
        "passing": 78,
        "dribbling": 84,
        "defending": 40,
        "physic": 75,
        "height_cm": 180,
        "weight_kg": 75
    }


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json["status"] == "success"


def test_valid_prediction(client):
    response = client.post(
        "/api/predict",
        json=valid_player_data()
    )

    assert response.status_code == 200
    assert response.json["status"] == "success"
    assert isinstance(response.json["predicted_overall"], (int, float))


def test_missing_features(client):
    response = client.post(
        "/api/predict",
        json={"age": 24, "potential": 88}
    )

    assert response.status_code == 400
    assert response.json["status"] == "error"
    assert "missing_features" in response.json


def test_invalid_numeric_input(client):
    data = valid_player_data()
    data["age"] = "twenty"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_null_value_is_imputed(client):
    data = valid_player_data()
    data["age"] = None

    response = client.post("/api/predict", json=data)

    assert response.status_code == 200
    assert response.json["status"] == "success"


def test_empty_value_is_imputed(client):
    data = valid_player_data()
    data["age"] = ""

    response = client.post("/api/predict", json=data)

    assert response.status_code == 200
    assert response.json["status"] == "success"


def test_non_finite_value_is_rejected(client):
    data = valid_player_data()
    data["age"] = "NaN"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400
    assert response.json["status"] == "error"


def test_invalid_json_body(client):
    response = client.post(
        "/api/predict",
        data='"invalid"',
        content_type="application/json"
    )

    assert response.status_code == 400
    assert response.json["status"] == "error"
def test_negative_age_is_rejected(client):
    data = valid_player_data()
    data["age"] = -5

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_age_above_maximum_is_rejected(client):
    data = valid_player_data()
    data["age"] = 300

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_potential_above_maximum_is_rejected(client):
    data = valid_player_data()
    data["potential"] = 150

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_negative_height_is_rejected(client):
    data = valid_player_data()
    data["height_cm"] = -100

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400