from io import BytesIO

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from api import security
from api.app import app


def test_local_requests():
    client = TestClient(app)
    assert client.get("/health", headers={"Host": "outside.example"}).status_code == 400
    assert client.post("/scan", headers={"Origin": "https://outside.example"}).status_code == 403
    origin = "http://localhost:5173"
    response = client.get("/health", headers={"Origin": origin})
    assert response.headers["access-control-allow-origin"] == origin
    assert client.post("/scan", data={"crop": "banana"}).status_code == 422
    assert client.post("/scan", content=iter([b"x" * security.MAX_IMAGE, b"x" * 65537])).status_code == 413


def test_image_checks(monkeypatch):
    stream = BytesIO()
    Image.new("RGB", (10, 10)).save(stream, "PNG")
    security.validate_image(stream, ".png")
    assert stream.tell() == 0
    with pytest.raises(HTTPException) as mismatch:
        security.validate_image(stream, ".jpg")
    assert mismatch.value.status_code == 400
    monkeypatch.setattr(security, "MAX_PIXELS", 99)
    with pytest.raises(HTTPException) as large:
        security.validate_image(stream, ".png")
    assert large.value.status_code == 413
