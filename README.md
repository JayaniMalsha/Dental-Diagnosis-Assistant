# DentAssistAI: Multimodal Explainable Dental Diagnosis Assistant

DentAssistAI is an advanced web-based diagnostic assistant that combines the power of **Computer Vision** and **Natural Language Processing (NLP)** to deliver accurate, explainable dental diagnoses. By analyzing intraoral images along with patient-provided symptom descriptions, it offers a holistic multimodal approach to dental healthcare.

## 🌟 Key Features

*   **Multimodal Diagnosis:** Analyzes both visual data (up to 3 intraoral images) and textual data (patient symptom descriptions) simultaneously using a Fusion Model architecture.
*   **Explainable AI (XAI):** 
    *   **Visual Explanations:** Generates **Grad-CAM heatmaps** to highlight the specific regions in the dental images that influenced the model's prediction.
    *   **Textual Explanations:** Extracts and highlights key symptom keywords from the patient's textual input using NLP techniques.
    *   **Multimodal Agreement:** Checks and displays whether the image-only and text-only models agree with the fusion model's final prediction, providing a measure of diagnostic consistency.
*   **Comprehensive Reporting:** Automatically generates detailed, downloadable **PDF diagnostic reports** containing the predicted disease, severity, risk level, confidence scores, recommendations, and progression timelines.
*   **User Management:** Secure user authentication system (Signup/Login) allowing patients to track their past consultation history across sessions.
*   **Feedback Mechanism:** Built-in form for users to provide ratings, text feedback, and screenshots to help improve the system continuously.

## 🛠️ Technology Stack

*   **Backend Framework:** FastAPI (with Uvicorn)
*   **Machine Learning / Deep Learning:** PyTorch, Torchvision, Transformers, Scikit-learn
*   **Computer Vision & NLP:** OpenCV, Pillow, SpaCy
*   **Database:** SQLite (via SQLAlchemy ORM)
*   **Templating Engine:** Jinja2 
*   **Report Generation:** ReportLab
*   **Frontend Technologies:** HTML, CSS, JavaScript (Bootstrap/Vanilla CSS)

## 🗂️ Project Structure

```text
├── app.py                  # Main FastAPI application & routes
├── database.py             # SQLAlchemy models (User, PatientCase, Feedback)
├── dental_symptoms.py      # Symptom dictionary/constants
├── models/                 # Neural Network architectures
│   ├── image_model/        # ResNet-18 based image feature extractor
│   ├── text_model/         # Transformer/NLP based text feature extractor
│   ├── fusion_model/       # Multimodal fusion network combining visual & text features
│   └── utils/              # Utility functions for heatmaps (Grad-CAM)
├── services/               # Core business logic
│   ├── predictor.py        # Central DentalPredictor class managing AI inference
│   ├── nlp_helper.py       # Symptom keyword extraction logic
│   └── report_generator.py # PDF report generation logic
├── static/                 # CSS, JS, and dynamically generated assets (heatmaps, PDFs)
├── templates/              # Jinja2 HTML templates for the UI
└── requirements.txt        # Python dependencies
```

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd dental-diagnosis-assistant/"New folder (3)"
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *Note: PyTorch installation might vary based on your hardware (CPU vs GPU).*

4. **Initialize the Database:**
   The SQLite database (`database.db`) is automatically initialized upon starting the application, based on the models defined in `database.py`.

5. **Download Missing NLP Models:**
   The system utilizes `spacy` for keyword extraction. You might need to download the English core web model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

6. **Run the FastAPI Application:**
   ```bash
   # Run using uvicorn directly
   uvicorn app:app --reload --host 127.0.0.1 --port 8000
   
   # Or run via Python
   python app.py
   ```

7. **Access the Application:**
   Open your web browser and navigate to: `http://127.0.0.1:8000`

## 🩺 Usage Guide

1.  **Sign Up / Log In:** Create a new account or log in with your existing credentials.
2.  **Navigate to Analysis (`/analyze`):** Access the main diagnostic interface.
3.  **Input Symptoms:** Type a detailed description of the dental symptoms you are experiencing.
4.  **Upload Images:** Upload up to 3 clear intraoral pictures showcasing the affected area.
5.  **Get Diagnosis:** Click 'Predict'. The system will quickly process the inputs and return:
    *   Predicted Dental Condition
    *   Severity Level & Risk Assessment
    *   Confidence Scores
    *   Grad-CAM Heatmaps indicating visual focus areas
    *   A comprehensive summary and actionable next steps
6.  **Download PDF:** Click the option to download the full diagnostic report for your records or to share with a dental professional.
7.  **Review History:** Access your past predictions on the Profile page.

## ⚠️ Disclaimer

**DentAssistAI is an artificial intelligence tool designed to assist in dental diagnosis and provide general information. It does NOT replace professional medical advice, diagnosis, or treatment.** Always seek the advice of your dentist or other qualified health provider with any questions you may have regarding a medical or dental condition.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
