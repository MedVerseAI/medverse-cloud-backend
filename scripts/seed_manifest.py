import argparse
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.database import SessionLocal
from app.models import AnatomicalEntity, AssetRelease


def infer_hemisphere(name: str) -> str | None:
    words = name.lower().split()
    if "left" in words:
        return "left"
    if "right" in words:
        return "right"
    return None


def seed_manifest(manifest_path: str, base_url: str | None = None, profile: str = "full_body_obj") -> None:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    schema_version = data.get("schema_version", "1.0.0")
    raw_assets = data.get("assets", [])

    unique_assets = {item["id"]: item for item in raw_assets}

    with SessionLocal() as db:
        release = db.execute(
            select(AssetRelease).where(
                AssetRelease.schema_version == schema_version,
                AssetRelease.profile == profile,
            )
        ).scalar_one_or_none()

        if release is None:
            release = AssetRelease(
                schema_version=schema_version,
                profile=profile,
                total_assets=len(unique_assets),
                base_storage_url=base_url,
            )
            db.add(release)
            db.flush()  # generates release.id so entities can link to it
        else:
            release.total_assets = len(unique_assets)
            if base_url is not None:
                release.base_storage_url = base_url

        rows = [
            {
                "id": item["id"],
                "release_id": release.id,
                "name": item["name"],
                "format": item["format"],
                "relative_path": item["relative_path"],
                "size_bytes": item["size_bytes"],
                "sha256": item["sha256"],
                "hemisphere": infer_hemisphere(item["name"]),
            }
            for item in unique_assets.values()
        ]

        batch_size = 500
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            stmt = pg_insert(AnatomicalEntity).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "release_id": stmt.excluded.release_id,
                    "name": stmt.excluded.name,
                    "format": stmt.excluded.format,
                    "relative_path": stmt.excluded.relative_path,
                    "size_bytes": stmt.excluded.size_bytes,
                    "sha256": stmt.excluded.sha256,
                    "hemisphere": stmt.excluded.hemisphere,
                },
            )
            db.execute(stmt)

        db.commit()
        print(f"Seeded release '{schema_version}' ({profile}) with {len(rows)} entities.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed manifest.json into PostgreSQL.")
    parser.add_argument("--manifest", default="data/manifest.json", help="Path to manifest.json")
    parser.add_argument("--base-url", default=None, help="Optional base storage URL (S3 / GitHub Releases)")
    parser.add_argument("--profile", default="full_body_obj", help="Asset release profile name")
    args = parser.parse_args()

    seed_manifest(manifest_path=args.manifest, base_url=args.base_url, profile=args.profile)