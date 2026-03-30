# app.py
from fastapi import FastAPI, Request, Form, File, UploadFile, Depends
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware
from typing import List, Optional
from pathlib import Path
import os
import time

from database import engine, Base, get_db, PatientCase, User, Feedback
from services.predictor import DentalPredictor
from services.report_generator import generate_pdf_report
from dental_symptoms import DENTAL_SYMPTOMS

# ------------------- APP SETUP -------------------
STATIC_FOLDER = "static"
os.makedirs(STATIC_FOLDER, exist_ok=True)

Base.metadata.create_all(bind=engine)

app = FastAPI()
app.add_middleware(SessionMiddleware, secret_key="secret123")

app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")

templates = Jinja2Templates(directory="templates")

# Flask-like flash messages
def flash(request: Request, message: str, category: str = "info"):
    if "_messages" not in request.session:
        request.session["_messages"] = []
    request.session["_messages"].append({"message": message, "category": category})

def get_flashed_messages(request: Request):
    messages = request.session.pop("_messages", [])
    return messages

templates.env.globals['get_flashed_messages'] = get_flashed_messages

# Initialize predictor service
predictor = DentalPredictor()
BASE_DIR = Path(__file__).resolve().parent

# ------------------- ROUTES -------------------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(
    request: Request,
    text: str = Form(...),
    images: List[UploadFile] = File(...),
    db: Session = Depends(get_db)
):
    try:
        # Check uploads
        if not images or len(images) == 0 or images[0].filename == "":
            return JSONResponse({"error": "No images uploaded"}, status_code=400)
        if len(images) > 3:
            return JSONResponse({"error": "Maximum 3 images allowed"}, status_code=400)

        # File objects for predictor
        file_objects = [img.file for img in images]

        # ---- PREDICTION ----
        start_inference = time.time()
        result = predictor.predict(text, file_objects)
        total_inference_time = time.time() - start_inference

        # ---- SAVE ORIGINAL IMAGES FOR FRONTEND ----
        original_image_paths = []
        for i, img in enumerate(images):
            try:
                from PIL import Image
                img_obj = Image.open(img.file).convert("RGB")
                orig_path = os.path.join(STATIC_FOLDER, f"input_{i}.png")
                img_obj.save(orig_path)
                original_image_paths.append(orig_path)
            except:
                continue

        # ---- PDF REPORT ----
        pdf_path = os.path.join(STATIC_FOLDER, "dental_report.pdf")
        generate_pdf_report(
            filename=pdf_path,
            disease=result['disease'],
            severity=result['severity'],
            risk=result['risk'],
            heatmap_path=result['heatmap_paths'][-1] if result['heatmap_paths'] else "",
            confidence=result['confidence'],
            keywords=result['keywords'],
            summary=result['summary'],
            recommendations=result['recommendations'],
            progression=result['progression']
        )

        # ---- SAVE TO DATABASE ----
        case = PatientCase(
            user_id=request.session.get('user_id'),
            patient_text=text,
            image_path=", ".join([img.filename for img in images]),
            predicted_disease=result['disease'],
            severity=result['severity'],
            risk=result['risk'],
            confidence_json=result['confidence'],
            keywords=", ".join(result['keywords']) if result['keywords'] else "",
            summary=result['summary'],
            recommendations=result['recommendations'],
            progression=result['progression'],
            heatmap_path=result['heatmap_paths'][-1] if result['heatmap_paths'] else "",
            pdf_path=pdf_path,
            image_text_agreement=result['agreement']
        )
        db.add(case)
        db.commit()

        # ---- RETURN JSON ----
        return JSONResponse({
            "disease": result['disease'],
            "severity": result['severity'],
            "risk": result['risk'],
            "confidence": result['confidence'],
            "heatmap_paths": result['heatmap_paths'],
            "original_image_paths": original_image_paths,  # <-- new
            "pdf_report": pdf_path,
            "suggested_next_steps": result['recommendations'],
            "disease_progression": result['progression'],
            "explainable_summary": result['summary'],
            "symptom_keywords": result['keywords'],
            "agreement": result['agreement'],
            "performance_times": {
                **result.get('perf_times', {}),
                "total_inference_sec": total_inference_time
            }
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# ------------------- FEEDBACK -------------------
@app.get("/feedback_page", response_class=HTMLResponse)
async def feedback_page(request: Request):
    return templates.TemplateResponse("feedback.html", {"request": request})

@app.post("/submit_feedback")
async def submit_feedback(
    email: str = Form(...),
    rating: int = Form(...),
    feedback: str = Form(...),
    category: str = Form(...),
    screenshot: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db)
):
    try:
        screenshot_path = ""
        if screenshot and screenshot.filename != "":
            screenshot_path = os.path.join("static", "feedback_screenshots", screenshot.filename)
            os.makedirs(os.path.dirname(screenshot_path), exist_ok=True)
            with open(screenshot_path, "wb") as buffer:
                buffer.write(screenshot.file.read())

        new_feedback = Feedback(
            email=email,
            rating=rating,
            feedback_text=feedback,
            category=category,
            screenshot_path=screenshot_path
        )
        db.add(new_feedback)
        db.commit()

        return JSONResponse({"message": "Feedback received successfully"}, status_code=200)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# ------------------- USER AUTH -------------------
@app.get('/signup', response_class=HTMLResponse)
async def signup_get(request: Request):
    return templates.TemplateResponse('signup.html', {"request": request})

@app.post('/signup')
async def signup_post(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.email == email).first()
    if user:
        return HTMLResponse("User already exists!")

    new_user = User(email=email, password=password)
    db.add(new_user)
    db.commit()
    return RedirectResponse(url='/login', status_code=303)

@app.get('/login', response_class=HTMLResponse)
async def login_get(request: Request):
    return templates.TemplateResponse('login.html', {"request": request})

@app.post('/login')
async def login_post(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.email == email, User.password == password).first()
    if user:
        request.session['user_id'] = user.id
        flash(request, "Login Successful! Welcome back.", "success")
        return RedirectResponse(url='/analyze', status_code=303)
    else:
        flash(request, "Invalid email or password. Please try again.", "error")
        return RedirectResponse(url='/login', status_code=303)

@app.get('/logout')
async def logout(request: Request):
    request.session.pop('user_id', None)
    return RedirectResponse(url='/login', status_code=303)

# ------------------- PROFILE & HISTORY -------------------
@app.get('/profile', response_class=HTMLResponse)
async def profile(request: Request, db: Session = Depends(get_db)):
    user_id = request.session.get('user_id')
    if not user_id:
        return RedirectResponse(url='/login', status_code=303)

    user = db.query(User).filter(User.id == user_id).first()
    cases = db.query(PatientCase).filter(PatientCase.user_id == user_id)\
        .order_by(PatientCase.created_at.desc()).all()
    return templates.TemplateResponse("profile.html", {"request": request, "user": user, "cases": cases})

@app.get("/privacy", response_class=HTMLResponse)
async def privacy(request: Request):
    return templates.TemplateResponse("privacy.html", {"request": request})

@app.get('/analyze', response_class=HTMLResponse)
async def analyze(request: Request):
    if 'user_id' not in request.session:
        return RedirectResponse(url='/login', status_code=303)
    return templates.TemplateResponse('analyze.html', {"request": request})

@app.get("/history")
async def history(request: Request, db: Session = Depends(get_db)):
    user_id = request.session.get('user_id')
    if not user_id:
        return JSONResponse([], status_code=401)
    
    cases = db.query(PatientCase).filter(PatientCase.user_id == user_id)\
        .order_by(PatientCase.created_at.desc()).all()
    return JSONResponse([{
        "id": c.id,
        "disease": c.predicted_disease,
        "severity": c.severity,
        "risk": c.risk,
        "date": c.created_at.strftime("%Y-%m-%d %H:%M"),
        "agreement": c.image_text_agreement
    } for c in cases])

# ------------------- RUN -------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)