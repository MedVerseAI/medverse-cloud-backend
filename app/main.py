from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.database import engine, get_db
from app.models import AnatomicalEntity, AssetRelease
from app.schemas import AnatomicalEntityOut, AssetReleaseOut, EntityListOut


@asynccontextmanager
async def lifespan(app: FastAPI):
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    yield


app = FastAPI(title="MedVerse Cloud API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health_check():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            vec_version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar()

        return {
            "status": "ok",
            "database": "connected",
            "pgvector": vec_version,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}")


@app.get("/api/v1/assets/latest", response_model=AssetReleaseOut)
def get_latest_assets(
    profile: str | None = Query(default=None, description="Optional profile filter"),
    db: Session = Depends(get_db),
):
    stmt = select(AssetRelease).order_by(AssetRelease.created_at.desc())
    if profile:
        stmt = stmt.where(AssetRelease.profile == profile)

    release = db.execute(stmt).scalars().first()
    if release is None:
        raise HTTPException(status_code=404, detail="No asset releases found")
    return release


@app.get("/api/v1/entities", response_model=EntityListOut)
def list_entities(
    name: str | None = Query(default=None, description="Search by part name"),
    group: str | None = Query(default=None, description="Filter by group/lobe"),
    hemisphere: str | None = Query(default=None, description="Filter by left/right"),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(AnatomicalEntity, AssetRelease.base_storage_url).join(
        AssetRelease, AnatomicalEntity.release_id == AssetRelease.id
    )

    if name:
        stmt = stmt.where(AnatomicalEntity.name.ilike(f"%{name}%"))
    if group:
        stmt = stmt.where(AnatomicalEntity.group_lobe.ilike(f"%{group}%"))
    if hemisphere:
        stmt = stmt.where(AnatomicalEntity.hemisphere.ilike(hemisphere))

    total = db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
    rows = db.execute(stmt.order_by(AnatomicalEntity.id).limit(limit).offset(offset)).all()

    items: list[AnatomicalEntityOut] = []
    for entity, base_url in rows:
        item = AnatomicalEntityOut.model_validate(entity)
        if base_url:
            item.download_url = f"{base_url.rstrip('/')}/{entity.relative_path.lstrip('/')}"
        items.append(item)

    return EntityListOut(total=total, limit=limit, offset=offset, items=items)