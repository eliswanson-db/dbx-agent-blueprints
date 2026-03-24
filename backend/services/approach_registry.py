from backend.models.approach import APPROACHES, Approach

_SHORT_ID_INDEX: dict[str, Approach] = {a.short_id: a for a in APPROACHES.values()}


def list_approaches(category: str | None = None) -> list[Approach]:
    """Return all registered approaches, optionally filtered by category."""
    approaches = list(APPROACHES.values())
    if category:
        approaches = [a for a in approaches if a.category == category]
    return approaches


def get_approach(approach_id: str) -> Approach | None:
    """Get a single approach by its full ID (e.g. 'R01_prompt_stuffing')."""
    return APPROACHES.get(approach_id)


def get_approach_by_short_id(short_id: str) -> Approach | None:
    """Get a single approach by its short ID (e.g. 'R01', 'A01')."""
    return _SHORT_ID_INDEX.get(short_id)


def get_endpoint_name(approach_id: str) -> str | None:
    """Get the model serving endpoint name for an approach."""
    approach = APPROACHES.get(approach_id)
    return approach.endpoint_name if approach else None
