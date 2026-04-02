
from sqlalchemy import create_engine, Column, Integer, String, Float, LargeBinary, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime
import os

DB_PATH = os.environ.get("GLOF_DB_PATH", "glof.db")
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    records = relationship("Record", back_populates="user")

class Record(Base):
    __tablename__ = "records"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    filename = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)

    width = Column(Integer)
    height = Column(Integer)
    glacier_area_px = Column(Integer)
    glacier_area_ratio = Column(Float)  # 0..1
    risk_score = Column(Float)

    # store a PNG overlay as bytes for quick re-display
    overlay_png = Column(LargeBinary)

    meta = Column(Text)  # json string for any extras
    user = relationship("User", back_populates="records")

def init_db():
    Base.metadata.create_all(bind=engine)
