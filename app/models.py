import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID

from app.database import Base


def utc_now():
    return datetime.now(timezone.utc)


# ==========================================
# 1. USERS & COURSES
# ==========================================
class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="student")  # student, teacher, admin
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class Course(Base):
    __tablename__ = "courses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(255), nullable=False)
    teacher_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class CourseEnrollment(Base):
    __tablename__ = "course_enrollments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    course_id = Column(UUID(as_uuid=True), ForeignKey("courses.id"), nullable=False)
    student_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    enrolled_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


# ==========================================
# 2. 3D ASSETS & ANATOMICAL ENTITIES
# ==========================================
class AssetRelease(Base):
    __tablename__ = "asset_releases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    schema_version = Column(String(50), nullable=False)  # e.g. "1.0.0" or "v0.2"
    profile = Column(String(50), nullable=True)          # e.g. "full_body_obj", "vr_quest3"
    total_assets = Column(Integer, nullable=False, default=0)
    base_storage_url = Column(Text, nullable=True)       # e.g. S3 or GitHub Releases folder URL
    bundle_url = Column(Text, nullable=True)             # optional single .glb/.fbx URL
    bundle_sha256 = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class AnatomicalEntity(Base):
    __tablename__ = "anatomical_entities"

    id = Column(String(100), primary_key=True)  # e.g. "FJ1252" from manifest.json
    release_id = Column(UUID(as_uuid=True), ForeignKey("asset_releases.id"), nullable=False)
    name = Column(String(255), nullable=False, index=True)
    format = Column(String(20), nullable=False)          # e.g. "obj", "glb"
    relative_path = Column(Text, nullable=False)         # e.g. "isa_BP3D_4.0_obj_99/FJ1252.obj"
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)

    # Optional medical metadata (for brain/anatomy filtering & AI)
    fma_id = Column(String(100), nullable=True)
    brainnetome_id = Column(String(100), nullable=True)
    group_lobe = Column(String(100), nullable=True, index=True)
    hemisphere = Column(String(50), nullable=True, index=True)
    synonyms = Column(JSONB, nullable=True)


# ==========================================
# 3. QUIZZES & STUDENT PROGRESS
# ==========================================
class Quiz(Base):
    __tablename__ = "quizzes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    course_id = Column(UUID(as_uuid=True), ForeignKey("courses.id"), nullable=True)
    title = Column(String(255), nullable=False)
    created_by = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    quiz_id = Column(UUID(as_uuid=True), ForeignKey("quizzes.id"), nullable=False)
    entity_id = Column(String(100), ForeignKey("anatomical_entities.id"), nullable=True)
    question_text = Column(Text, nullable=False)
    options = Column(JSONB, nullable=False)  # e.g. ["Option A", "Option B", ...]
    correct_answer = Column(String(255), nullable=False)


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    quiz_id = Column(UUID(as_uuid=True), ForeignKey("quizzes.id"), nullable=False)
    student_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    platform = Column(String(20), nullable=False)  # "vr" or "web"
    score = Column(Float, nullable=True)
    completed_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class AttemptAnswer(Base):
    __tablename__ = "attempt_answers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    attempt_id = Column(UUID(as_uuid=True), ForeignKey("quiz_attempts.id"), nullable=False)
    question_id = Column(UUID(as_uuid=True), ForeignKey("quiz_questions.id"), nullable=False)
    selected_answer = Column(String(255), nullable=False)
    is_correct = Column(Boolean, nullable=False)


# ==========================================
# 4. AI TUTOR KNOWLEDGE BASE (RAG + pgvector)
# ==========================================
class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(255), nullable=False)
    source_url = Column(Text, nullable=True)
    license = Column(String(100), nullable=True)
    attribution = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("knowledge_documents.id"), nullable=False)
    entity_id = Column(String(100), ForeignKey("anatomical_entities.id"), nullable=True, index=True)
    chunk_text = Column(Text, nullable=False)
    search_vector = Column(TSVECTOR, nullable=True)     # For exact keyword search
    embedding = Column(HALFVEC(1536), nullable=True)    # For AI meaning search

    __table_args__ = (
        Index("ix_knowledge_chunks_search_vector", "search_vector", postgresql_using="gin"),
        Index(
            "ix_knowledge_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
    )