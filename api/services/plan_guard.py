# api/services/plan_guard.py

import jwt
import pandas as pd
from fastapi import HTTPException, Request

from configs.settings import ENVIRONMENT, JWT_SECRET
from utils.logger import get_logger

logger = get_logger(__name__)

PLAN_LIMITS = {
    "free": {
        "max_file_size_mb": 5,
        "max_rows": 1000,
        "analyses_per_month": 1,
        "pdf_report": False,
        "shap_access": False,
        "ai_summary": False,
    },
    "starter": {
        "max_file_size_mb": 50,
        "max_rows": 50000,
        "analyses_per_month": 10,
        "pdf_report": True,
        "shap_access": True,
        "ai_summary": True,
    },
    "pro": {
        "max_file_size_mb": 500,
        "max_rows": 500000,
        "analyses_per_month": -1,
        "pdf_report": True,
        "shap_access": True,
        "ai_summary": True,
    },
}


def get_caller(request: Request) -> tuple[str, str]:
    """
    The caller's plan and identity. In development everybody is "pro". In production both come from a signed
    token ("plan" and "sub"); without a valid one the caller is "free" and known by their address.
    """
    if ENVIRONMENT != "production":
        return "pro", "developer"

    visitor = "free", request.client.host if request.client else "unknown"
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme != "Bearer" or not JWT_SECRET:  # an empty secret would accept anybody's token
        return visitor
    try:
        claims = jwt.decode(token.strip(), JWT_SECRET, algorithms=["HS256"], options={"require": ["sub", "exp"]})
    except jwt.PyJWTError as error:
        logger.warning("Token refused: %s", error)
        return visitor
    return (claims["plan"] if claims.get("plan") in PLAN_LIMITS else "free"), str(claims["sub"])


def check_row_limit(df: pd.DataFrame, plan: str) -> None:
    limits = PLAN_LIMITS.get(plan, PLAN_LIMITS["free"])
    row_count = len(df)

    if row_count > limits["max_rows"]:
        upgrade_to = "starter" if plan == "free" else "pro"

        raise HTTPException(
            status_code=403,
            detail={
                "error": f"The file has {row_count:,} rows, and the '{plan}' plan allows {limits['max_rows']:,}. Upload a part of it, for example one year.",
                "limit": limits["max_rows"],
                "your_rows": row_count,
                "upgrade_to": upgrade_to,
            },
        )
