"""
FastAPI dependency providers.

Supplies injected instances of services, DB session, settings, and API key pools
to route handlers via Depends(). No business logic lives here.
"""

from typing import Annotated

from fastapi import Depends

from core.config import Settings, get_settings

# ── Settings ──────────────────────────────────────────────────────────────────

SettingsDep = Annotated[Settings, Depends(get_settings)]


# ── Project resolution ────────────────────────────────────────────────────────
# Routes declare:  project_id: ProjectIdDep
# Resolved from query param; can be extended to read from JWT or header.

def get_project_id(
    project_id: str | None = None,
) -> str | None:
    """
    Resolve project_id from query param.
    Extend here to support JWT claims, X-Project-Id header, etc.
    """
    return project_id


ProjectIdDep = Annotated[str | None, Depends(get_project_id)]


# ── Future service providers ──────────────────────────────────────────────────
# Uncomment as each service is implemented:
#
# from services.project_service    import ProjectService
# from services.scene_service      import SceneService
# from services.shot_service       import ShotService
# from services.entity_service     import EntityService
# from services.image_service      import ImageService
# from services.bible_service      import BibleService
# from services.continuity_service import ContinuityService
#
# def get_project_service(s: SettingsDep) -> ProjectService:
#     return ProjectService(settings=s)
#
# ProjectServiceDep = Annotated[ProjectService, Depends(get_project_service)]

