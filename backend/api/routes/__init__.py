"""
Route aggregator.

Import every sub-router here and expose a single `router` for main.py to include.
Add new routers as features are implemented.
"""

from fastapi import APIRouter

# Feature routers (uncomment as each module is implemented)
# from api.routes.projects import router as projects_router
# from api.routes.scenes   import router as scenes_router
# from api.routes.shots    import router as shots_router
# from api.routes.entities import router as entities_router
# from api.routes.images   import router as images_router
# from api.routes.bible    import router as bible_router

router = APIRouter()

# router.include_router(projects_router, prefix="/projects", tags=["Projects"])
# router.include_router(scenes_router,   prefix="/scenes",   tags=["Scenes"])
# router.include_router(shots_router,    prefix="/shots",    tags=["Shots"])
# router.include_router(entities_router, prefix="/entities", tags=["Entities"])
# router.include_router(images_router,   prefix="/images",   tags=["Images"])
# router.include_router(bible_router,    prefix="/bible",    tags=["Bible"])
