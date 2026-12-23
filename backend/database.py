"""SQLAlchemy SQLite database for AI CropSense (Field Scans & Irrigation Logs)."""
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = ARTIFACTS_DIR / "cropsense.db"
engine = create_engine(f"sqlite:///{DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class FieldScan(Base):
    __tablename__ = "field_scans"

    id = Column(Integer, primary_key=True, index=True)
    field_name = Column(String(120), nullable=False)
    crop = Column(String(64), nullable=False)
    stage = Column(String(40), nullable=False)
    area_acres = Column(Float, nullable=False)
    lat = Column(Float, nullable=False)
    lng = Column(Float, nullable=False)
    ndvi = Column(Float, nullable=False)
    ndwi = Column(Float, nullable=False)
    evi = Column(Float, nullable=False)
    soil_moisture_pct = Column(Float, nullable=False)
    temp_c = Column(Float, nullable=False)
    rainfall_mm = Column(Float, nullable=False)
    health_class = Column(String(40), nullable=False)
    severity = Column(String(16), nullable=False)
    health_score = Column(Float, nullable=False)
    liters_per_acre = Column(Integer, nullable=False)
    total_liters = Column(Integer, nullable=False)
    irrigated = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "field_name": self.field_name,
            "crop": self.crop,
            "stage": self.stage,
            "area_acres": self.area_acres,
            "lat": self.lat,
            "lng": self.lng,
            "ndvi": self.ndvi,
            "ndwi": self.ndwi,
            "evi": self.evi,
            "soil_moisture_pct": self.soil_moisture_pct,
            "temp_c": self.temp_c,
            "rainfall_mm": self.rainfall_mm,
            "health_class": self.health_class,
            "severity": self.severity,
            "health_score": self.health_score,
            "liters_per_acre": self.liters_per_acre,
            "total_liters": self.total_liters,
            "irrigated": self.irrigated,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
