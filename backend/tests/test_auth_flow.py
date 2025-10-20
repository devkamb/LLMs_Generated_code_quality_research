import uuid
import sys, pathlib

# Ensure backend/src is on path even if pytest config isn't picked up
BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / 'src'
sys.path.append(str(SRC_DIR))

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)

def test_register_login_and_me():
    # unique email per test run
    email = f"test_{uuid.uuid4().hex[:8]}@example.com"
    password = "TestPass123!"
    # Register
    resp = client.post("/api/v1/users/register", json={"email": email, "password": password, "full_name": "Test User"})
    assert resp.status_code == 200, resp.text
    user = resp.json()
    assert user["email"] == email
    # Login
    login_resp = client.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert login_resp.status_code == 200, login_resp.text
    token_data = login_resp.json()
    assert "access_token" in token_data
    # /users/me
    me_resp = client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token_data['access_token']}"})
    assert me_resp.status_code == 200, me_resp.text
    me = me_resp.json()
    assert me["email"] == email
