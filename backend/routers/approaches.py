from dataclasses import asdict
from typing import Optional
from fastapi import APIRouter

from backend.models.approach import APPROACHES
from backend.services.approach_registry import list_approaches

router = APIRouter(prefix="/approaches", tags=["approaches"])

_ID_BY_APPROACH = {id(a): key for key, a in APPROACHES.items()}


@router.get("")
async def get_approaches(category: Optional[str] = None):
    """Return all registered approaches, optionally filtered by category."""
    results = []
    for a in list_approaches(category):
        d = asdict(a)
        d["id"] = _ID_BY_APPROACH.get(id(a), a.short_id)
        results.append(d)
    return results
