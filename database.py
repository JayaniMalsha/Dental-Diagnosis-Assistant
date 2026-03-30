from sqlalchemy import Column, Integer, String, Text, Boolean, JSON, DateTime, ForeignKey, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from datetime import datetime

Base = declarative_base()

DATABASE_URL = "sqlite:///instance/dental_ai.db" # match existing location if any, wait, it was sqlite:///dental_ai.db which translates to instance/dental_ai.db in Flask usually, but let's just use sqlite:///dental_ai.db (in root) or check where it was.

# Wait, in Flask `sqlite:///dental_ai.db` relative path creates it in `instance/` folder since Flask 2.3+.
# To keep compatibility with existing data, I will point it to `instance/dental_ai.db`.

engine = create_engine(
    "sqlite:///instance/dental_ai.db", connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# User table for login system
class User(Base):
    __tablename__ = "user"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(120), unique=True, nullable=False, index=True)
    password = Column(String(200), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

# Patient case table
class PatientCase(Base):
    __tablename__ = "patient_case"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey('user.id'))
    patient_text = Column(Text)
    image_path = Column(String(255))
    predicted_disease = Column(String(100))
    severity = Column(String(50))
    risk = Column(String(50))
    confidence_json = Column(JSON)
    keywords = Column(Text)
    summary = Column(Text)
    recommendations = Column(Text)
    progression = Column(Text)
    heatmap_path = Column(String(255))
    pdf_path = Column(String(255))
    image_text_agreement = Column(Boolean)
    created_at = Column(DateTime, default=datetime.utcnow)

# ------------------ Feedback model ------------------
class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(120), nullable=False)
    category = Column(String(50), nullable=False)
    rating = Column(Integer, nullable=False)
    feedback_text = Column(Text, nullable=False)
    screenshot_path = Column(String(250))
    created_at = Column(DateTime, default=datetime.utcnow)