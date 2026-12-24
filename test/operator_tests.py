"""Operator vs listener: a guest on the network can listen, never configure or spend keys."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import create_app
from backend.utils.operator import is_local_operator

TOKEN = "operator-token-for-tests-0123456789"


@pytest.fixture
def lan(monkeypatch):
    monkeypatch.setenv("BP_OPERATOR_TOKEN", TOKEN)
    with TestClient(create_app(), base_url="http://192.168.1.10:8000", client=("192.168.1.55", 50000)) as c:
        guest = c.post("/api/guest").json()["token"]
        c.headers["Authorization"] = f"Bearer {guest}"
        c.guest = guest
        yield c


@pytest.mark.parametrize("method,path", [
    ("patch", "/api/config"), ("put", "/api/config"), ("post", "/api/config/reset"),
    ("post", "/api/providers"), ("post", "/api/providers/openrouter/test"), ("delete", "/api/providers/x"),
    ("post", "/api/models"), ("post", "/api/models/install"), ("delete", "/api/models/x"),
    ("post", "/api/route"), ("post", "/api/catalog/refresh"), ("post", "/api/room"), ("post", "/initialize"),
    ("delete", "/api/voice-reference?name=a.wav"), ("get", "/api/voice-reference"),
    ("get", "/api/metrics"),
])
def test_lan_guest_is_refused(lan, method, path):
    assert getattr(lan, method)(path).status_code == 403


@pytest.mark.parametrize("path", ["/ws", "/ws/room?room=r", "/ws/listen?room=r&role=speaker"])
def test_lan_guest_cannot_speak(lan, path):
    sep = "&" if "?" in path else "?"
    with pytest.raises(WebSocketDisconnect) as e:
        with lan.websocket_connect(f"{path}{sep}token={lan.guest}") as ws:
            ws.receive_json()
    assert e.value.code == 4003


def test_lan_guest_can_still_listen_and_read(lan):
    assert lan.get("/api/health").status_code == 200
    with lan.websocket_connect(f"/ws/listen?room=nope&lang=en&token={lan.guest}") as ws:
        assert "no such room" in ws.receive_json()["message"]


def test_operator_link_signs_the_browser_in(lan):
    r = lan.get(f"/?operator={TOKEN}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert lan.post("/api/room").status_code == 200


def test_wrong_token_does_not_sign_in(lan):
    lan.get("/?operator=wrong", follow_redirects=False)
    assert lan.post("/api/room").status_code == 403


@pytest.mark.parametrize("client,host,extra,expected", [
    ("127.0.0.1", "localhost:8000", {}, True),
    ("::1", "[::1]:8000", {}, True),
    ("192.168.1.55", "localhost:8000", {}, False),
    ("127.0.0.1", "attacker.example:8000", {}, False),            # DNS rebinding
    ("127.0.0.1", "localhost", {"x-forwarded-for": "1.2.3.4"}, False),  # behind a proxy
])
def test_local_operator_rule(client, host, extra, expected):
    assert is_local_operator(client, {"host": host, **extra}) is expected


def test_local_shortcut_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("BP_REQUIRE_OPERATOR_TOKEN", "1")
    assert is_local_operator("127.0.0.1", {"host": "localhost"}) is False
