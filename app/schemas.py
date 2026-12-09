from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class AssetReleaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    schema_version: str
    profile: str | None
    total_assets: int
    base_storage_url: str | None
    bundle_url: str | None
    bundle_sha256: str | None
    created_at: datetime


class AnatomicalEntityOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    release_id: UUID
    name: str
    format: str
    relative_path: str
    download_url: str | None = None
    size_bytes: int
    sha256: str
    fma_id: str | None
    brainnetome_id: str | None
    group_lobe: str | None
    hemisphere: str | None
    synonyms: list[str] | None


class EntityListOut(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[AnatomicalEntityOut]