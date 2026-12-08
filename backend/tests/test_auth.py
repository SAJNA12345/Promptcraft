"""Tests for JWT auth endpoints and password hashing."""

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app

TEST_ENGINE = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def _setup_client() -> TestClient:
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)
    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


def test_register_login_and_me() -> None:
    client = _setup_client()
    try:
        reg = client.post(
            "/api/auth/register",
            json={"name": "Maya Lin", "email": "maya@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        data = reg.json()
        assert data["access_token"]
        assert data["user"]["email"] == "maya@example.com"

        me = client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {data['access_token']}"},
        )
        assert me.status_code == 200
        assert me.json()["name"] == "Maya Lin"

        login = client.post(
            "/api/auth/login",
            json={"email": "MAYA@example.com", "password": "Password123!"},
        )
        assert login.status_code == 200
        assert login.json()["access_token"]
    finally:
        app.dependency_overrides.clear()


def test_duplicate_email_and_invalid_login() -> None:
    client = _setup_client()
    try:
        client.post(
            "/api/auth/register",
            json={"name": "Sam", "email": "sam@example.com", "password": "Password123!"},
        )
        dup = client.post(
            "/api/auth/register",
            json={"name": "Sam 2", "email": "sam@example.com", "password": "Password123!"},
        )
        assert dup.status_code == 409

        bad = client.post(
            "/api/auth/login",
            json={"email": "sam@example.com", "password": "wrongpassword"},
        )
        assert bad.status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_register_accepts_username_alias_and_validates() -> None:
    client = _setup_client()
    try:
        reg = client.post(
            "/api/auth/register",
            json={"username": "Priya Nair", "email": "priya@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        assert reg.json()["user"]["name"] == "Priya Nair"

        invalid = client.post(
            "/api/auth/register",
            json={"name": "A", "email": "not-an-email", "password": "123"},
        )
        assert invalid.status_code == 422
        assert isinstance(invalid.json()["detail"], list)
    finally:
        app.dependency_overrides.clear()
