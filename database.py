from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

# User table for login system
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# Patient case table
class PatientCase(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    patient_text = db.Column(db.Text)
    image_path = db.Column(db.String(255))
    predicted_disease = db.Column(db.String(100))
    severity = db.Column(db.String(50))
    risk = db.Column(db.String(50))
    confidence_json = db.Column(db.JSON)
    keywords = db.Column(db.Text)
    summary = db.Column(db.Text)
    recommendations = db.Column(db.Text)
    progression = db.Column(db.Text)
    heatmap_path = db.Column(db.String(255))
    pdf_path = db.Column(db.String(255))
    image_text_agreement = db.Column(db.Boolean)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ------------------ Feedback model ------------------
class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(50), nullable=False)
    rating = db.Column(db.Integer, nullable=False)
    feedback_text = db.Column(db.Text, nullable=False)
    screenshot_path = db.Column(db.String(250))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)