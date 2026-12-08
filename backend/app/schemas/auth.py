"""Authentication request and response schemas."""

from datetime import datetime
from pydantic import AliasChoices, BaseModel, ConfigDict, EmailStr, Field


class UserRegisterRequest(BaseModel):
    """Payload to register a new user account."""

    name: str = Field(
        ...,
        min_length=2,
        max_length=120,
        validation_alias=AliasChoices("name", "username"),
        examples=["Aarav Sharma"],
    )
    email: EmailStr = Field(..., examples=["aarav@example.com"])
    password: str = Field(..., min_length=8, max_length=128, examples=["SecurePass123!"])


class UserLoginRequest(BaseModel):
    """Payload to authenticate an existing user."""

    email: EmailStr = Field(..., examples=["aarav@example.com"])
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    """Public user profile returned by auth endpoints."""

    id: int
    name: str
    email: EmailStr
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TokenResponse(BaseModel):
    """JWT access token paired with authenticated user info."""

    access_token: str
    token_type: str = "bearer"
    user: UserResponse
