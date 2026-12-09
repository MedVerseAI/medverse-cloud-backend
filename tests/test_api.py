from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.database import SessionLocal
from app.main import app
from app.models import AnatomicalEntity, KnowledgeChunk, KnowledgeDocument

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert data["pgvector"] is not None


def test_latest_assets_endpoint():
    response = client.get("/api/v1/assets/latest")
    assert response.status_code == 200
    data = response.json()
    assert data["total_assets"] == 2234
    assert data["schema_version"] == "1.0.0"


def test_entities_search_endpoint():
    response = client.get(
        "/api/v1/entities", params={"name": "hippocampus", "hemisphere": "left"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    assert any("hippocampus" in item["name"].lower() for item in data["items"])
    assert all(item["hemisphere"] == "left" for item in data["items"])


def test_knowledge_chunks_hnsw_vector_query():
    with SessionLocal() as db:
        entity = db.query(AnatomicalEntity).filter(AnatomicalEntity.id == "FJ1759").first()
        assert entity is not None

        doc = KnowledgeDocument(title="Test Neuroanatomy Doc", license="CC-BY-4.0")
        db.add(doc)
        db.flush()

        sample_vector = [1.0] + [0.0] * 1535
        chunk = KnowledgeChunk(
            document_id=doc.id,
            entity_id=entity.id,
            chunk_text="The hippocampus plays a major role in memory consolidation.",
            embedding=sample_vector,
        )
        db.add(chunk)
        db.commit()

        try:
            query_vector = [1.0] + [0.0] * 1535
            result = (
                db.query(KnowledgeChunk)
                .filter(KnowledgeChunk.entity_id == entity.id)
                .order_by(KnowledgeChunk.embedding.cosine_distance(query_vector))
                .first()
            )
            assert result is not None
            assert result.id == chunk.id
        finally:
            db.execute(delete(KnowledgeChunk).where(KnowledgeChunk.id == chunk.id))
            db.execute(delete(KnowledgeDocument).where(KnowledgeDocument.id == doc.id))
            db.commit()