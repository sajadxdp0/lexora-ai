"""Authentication endpoints."""

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.exceptions import AuthenticationError, ServiceUnavailableError, ValidationError
from app.core.logging import get_logger
from app.core.security import (
    PasswordTooLongError,
    create_access_token,
    create_refresh_token,
    get_password_hash,
    get_token_ttl_seconds,
    oauth2_scheme,
    verify_password,
    verify_token_type,
)
from app.core.token_blacklist import blacklist_token, claim_token
from app.deps import CurrentUser, DBSession
from app.models.user import RefreshRequest, Token, UserCreate, UserResponse
from app.schemas.database import User

logger = get_logger(__name__)

router = APIRouter()


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(user_data: UserCreate, db: DBSession) -> User:
    """Register a user with a normalized, case-insensitive email address."""
    email = user_data.email.strip().lower()
    result = await db.execute(select(User).where(User.email == email))
    if result.scalar_one_or_none() is not None:
        raise ValidationError("Email already registered")

    try:
        password_hash = get_password_hash(user_data.password)
    except PasswordTooLongError as exc:
        raise ValidationError(str(exc)) from exc

    user = User(
        email=email,
        password_hash=password_hash,
        full_name=user_data.full_name,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ValidationError("Email already registered") from exc
    await db.refresh(user)

    logger.info("user_registered", user_id=user.id, email=user.email)
    return user


@router.post("/login", response_model=Token)
async def login(
    db: DBSession,
    form_data: OAuth2PasswordRequestForm = Depends(),
) -> dict:
    """Log in with a case-insensitive email and issue an access/refresh pair."""
    email = form_data.username.strip().lower()
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    if not user or not verify_password(form_data.password, user.password_hash):
        raise AuthenticationError("Incorrect email or password")
    if not user.is_active:
        raise AuthenticationError("User account is disabled")

    logger.info("user_logged_in", user_id=user.id)
    return {
        "access_token": create_access_token(user.id),
        "refresh_token": create_refresh_token(user.id),
        "token_type": "bearer",
    }


@router.post("/refresh", response_model=Token)
async def refresh_token(refresh_data: RefreshRequest, db: DBSession) -> dict:
    """Atomically consume a refresh token before issuing its replacement pair."""
    payload = verify_token_type(refresh_data.refresh_token, "refresh")
    token_id = payload["jti"]
    result = await db.execute(select(User).where(User.id == payload["sub"]))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise AuthenticationError("Invalid refresh token")

    if not await claim_token(token_id, get_token_ttl_seconds(payload)):
        raise AuthenticationError("Refresh token has been revoked")

    return {
        "access_token": create_access_token(user.id),
        "refresh_token": create_refresh_token(user.id),
        "token_type": "bearer",
    }


@router.post("/logout")
async def logout(
    current_user: CurrentUser,
    token: str | None = Depends(oauth2_scheme),
) -> dict:
    """Log out only after the current access token's revocation is stored."""
    if token is None:
        raise AuthenticationError("Bearer token required")
    payload = verify_token_type(token, "access")
    stored = await blacklist_token(
        payload["jti"],
        get_token_ttl_seconds(payload),
        user_id=current_user.id,
    )
    if not stored:
        raise ServiceUnavailableError("Token revocation service is unavailable")

    logger.info("user_logged_out", user_id=current_user.id)
    return {"message": "Successfully logged out"}


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(current_user: CurrentUser) -> User:
    """Get current user information."""
    return current_user
