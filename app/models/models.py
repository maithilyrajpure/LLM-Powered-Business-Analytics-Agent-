from sqlalchemy import (
    Column, String, Integer, Float, DateTime, Text, Boolean,
    ForeignKey, JSON, Enum as SAEnum
)
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from app.core.database import Base
from app.core.config import settings
import uuid
import enum


class QueryStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    datasets = relationship("Dataset", back_populates="owner", cascade="all, delete-orphan")
    queries = relationship("AnalyticsQuery", back_populates="user", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    schema_info = Column(JSON)
    row_count = Column(Integer, default=0)
    file_path = Column(String(500))
    table_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    owner_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    owner = relationship("User", back_populates="datasets")
    queries = relationship("AnalyticsQuery", back_populates="dataset")
    embeddings = relationship("DataEmbedding", back_populates="dataset", cascade="all, delete-orphan")


class DataEmbedding(Base):
    __tablename__ = "data_embeddings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("datasets.id"), nullable=False)
    content = Column(Text, nullable=False)
    content_type = Column(String(50))
    # Dimension read from settings so it always matches .env VECTOR_DIMENSION
    embedding = Column(Vector(settings.VECTOR_DIMENSION))
    metadata_ = Column("metadata", JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    dataset = relationship("Dataset", back_populates="embeddings")


class AnalyticsQuery(Base):
    __tablename__ = "analytics_queries"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    natural_language_query = Column(Text, nullable=False)
    generated_sql = Column(Text)
    query_result = Column(JSON)
    insight_text = Column(Text)
    chart_config = Column(JSON)
    status = Column(SAEnum(QueryStatus, native_enum=False, length=50), default=QueryStatus.PENDING)
    error_message = Column(Text)
    execution_time_ms = Column(Float)
    tokens_used = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="queries")
    dataset = relationship("Dataset", back_populates="queries")


class BusinessInsight(Base):
    __tablename__ = "business_insights"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(500), nullable=False)
    insight_text = Column(Text, nullable=False)
    category = Column(String(100))
    tags = Column(ARRAY(String))
    embedding = Column(Vector(settings.VECTOR_DIMENSION))
    source_query_id = Column(UUID(as_uuid=True), ForeignKey("analytics_queries.id"))
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    upvotes = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
