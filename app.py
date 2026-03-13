# app.py

from flask import Flask, request, jsonify, render_template, redirect, url_for, session
from pathlib import Path
import os
import time

from flask_mail import Mail, Message
from database import db, PatientCase, User, Feedback
from services.predictor import DentalPredictor
from services.report_generator import generate_pdf_report
from services.nlp_helper import extract_symptom_keywords
from dental_symptoms import DENTAL_SYMPTOMS

# ------------------- APP SETUP -------------------
STATIC_FOLDER = "static"
os.makedirs(STATIC_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_FOLDER)
app.secret_key = "secret123"

# >>> DATABASE CONFIG
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///dental_ai.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db.init_app(app)
# <<< DATABASE CONFIG

# Initialize predictor service
predictor = DentalPredictor()
BASE_DIR = Path(__file__).resolve().parent

# ------------------- ROUTES -------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        text = request.form["text"]
        images = request.files.getlist("images")

        if not images:
            return jsonify({"error": "No images uploaded"}), 400
        if len(images) > 3:
            return jsonify({"error": "Maximum 3 images allowed"}), 400

        # ---- PREDICTION ----
        start_inference = time.time()  # PERF MONITOR: total inference timer
        result = predictor.predict(text, images)
        total_inference_time = time.time() - start_inference

        # ---- PDF REPORT ----
        pdf_path = os.path.join(STATIC_FOLDER, "dental_report.pdf")
        generate_pdf_report(
            filename=pdf_path,
            disease=result['disease'],
            severity=result['severity'],
            risk=result['risk'],
            heatmap_path=result['heatmap_paths'][-1],
            confidence=result['confidence'],
            keywords=result['keywords'],
            summary=result['summary'],
            recommendations=result['recommendations'],
            progression=result['progression']
        )

        # ---- SAVE TO DATABASE ----
        case = PatientCase(
            user_id=session.get('user_id'),
            patient_text=text,
            image_path=", ".join([img.filename for img in images]),
            predicted_disease=result['disease'],
            severity=result['severity'],
            risk=result['risk'],
            confidence_json=result['confidence'],
            keywords=", ".join(result['keywords']),
            summary=result['summary'],
            recommendations=result['recommendations'],
            progression=result['progression'],
            heatmap_path=result['heatmap_paths'][-1],
            pdf_path=pdf_path,
            image_text_agreement=result['agreement']
        )
        db.session.add(case)
        db.session.commit()

        # ---- RETURN JSON WITH PERF MONITORING ----
        return jsonify({
            "disease": result['disease'],
            "severity": result['severity'],
            "risk": result['risk'],
            "confidence": result['confidence'],
            "heatmap_paths": result['heatmap_paths'],
            "pdf_report": pdf_path,
            "suggested_next_steps": result['recommendations'],
            "disease_progression": result['progression'],
            "explainable_summary": result['summary'],
            "symptom_keywords": result['keywords'],
            "agreement": result['agreement'],
            "performance_times": {  # PERF MONITOR
                **result.get('perf_times', {}),
                "total_inference_sec": total_inference_time
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------- FEEDBACK -------------------
@app.route("/feedback_page")
def feedback_page():
    return render_template("feedback.html")

@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    try:
        email = request.form.get("email")
        rating = request.form.get("rating")
        feedback_text = request.form.get("feedback")
        category = request.form.get("category")
        screenshot_file = request.files.get("screenshot")

        screenshot_path = None
        if screenshot_file and screenshot_file.filename != "":
            screenshot_path = os.path.join("static", "feedback_screenshots", screenshot_file.filename)
            os.makedirs(os.path.dirname(screenshot_path), exist_ok=True)
            screenshot_file.save(screenshot_path)

        new_feedback = Feedback(
            email=email,
            rating=int(rating),
            feedback_text=feedback_text,
            category=category,
            screenshot_path=screenshot_path
        )
        db.session.add(new_feedback)
        db.session.commit()

        return jsonify({"message": "Feedback received successfully"}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ------------------- USER AUTH -------------------
@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            return "User already exists!"

        new_user = User(email=email, password=password)
        db.session.add(new_user)
        db.session.commit()
        return redirect('/login')

    return render_template('signup.html')


@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        user = User.query.filter_by(email=email, password=password).first()
        if user:
            session['user_id'] = user.id
            return redirect('/')
        return "Invalid login"

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect('/login')


# ------------------- PROFILE & HISTORY -------------------
@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect('/login')

    user = User.query.get(session['user_id'])
    cases = PatientCase.query.filter_by(user_id=user.id).order_by(PatientCase.created_at.desc()).all()
    return render_template("profile.html", user=user, cases=cases)

@app.route("/privacy")
def privacy():
    return render_template("privacy.html")

@app.route('/analyze')
def analyze():
    if 'user_id' not in session:
        return redirect('/login')
    return render_template('analyze.html')


@app.route("/history")
def history():
    cases = PatientCase.query.filter_by(user_id=session.get('user_id'))\
        .order_by(PatientCase.created_at.desc()).all()
    return jsonify([{
        "id": c.id,
        "disease": c.predicted_disease,
        "severity": c.severity,
        "risk": c.risk,
        "date": c.created_at.strftime("%Y-%m-%d %H:%M"),
        "agreement": c.image_text_agreement
    } for c in cases])


# ------------------- RUN -------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)