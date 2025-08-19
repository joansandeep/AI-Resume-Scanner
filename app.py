from flask import Flask, request, render_template, flash
import pickle
import chardet
import fitz
from docx import Document
import os
from preprocess import clean_text
from werkzeug.utils import secure_filename

# --- Config ---
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB limit

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "devkey")
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# --- Load Model & Vectorizer ---
try:
    model = pickle.load(open('model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    print(f"✅ Model & Vectorizer loaded. Features: {len(vectorizer.get_feature_names_out())}")
except FileNotFoundError:
    raise RuntimeError("❌ model.pkl or vectorizer.pkl not found. Train the model first.")

# --- Helpers ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def detect_encoding(file):
    raw_data = file.read(10000)
    result = chardet.detect(raw_data)
    file.seek(0)
    return result['encoding'] or 'utf-8'

def extract_text_from_pdf(pdf_file):
    text = ""
    try:
        with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
        pdf_file.seek(0)
    except Exception as e:
        text = f""
    return text.strip()

def extract_text_from_word(word_file):
    text = ""
    try:
        doc = Document(word_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
        word_file.seek(0)
    except Exception as e:
        text = ""
    return text.strip()

def extract_resume_text(file):
    """Decide extraction method based on extension"""
    filename = file.filename.lower()
    if filename.endswith('.pdf'):
        return extract_text_from_pdf(file)
    elif filename.endswith('.docx'):
        return extract_text_from_word(file)
    else:
        encoding = detect_encoding(file)
        return file.read().decode(encoding, errors='ignore').strip()

# --- Routes ---
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    resume_content = ""

    if request.method == 'POST':
        file = request.files.get('resume')
        if not file or file.filename == '':
            flash("Please upload a resume file!", "warning")
            return render_template('index.html')

        if not allowed_file(file.filename):
            flash("Invalid file type. Only PDF, DOCX, TXT are allowed.", "danger")
            return render_template('index.html')

        try:
            resume_content = extract_resume_text(file)

            if resume_content:
                cleaned = clean_text(resume_content)
                features = vectorizer.transform([cleaned])

                # For single-label trained models
                prediction = model.predict(features)[0]

                flash(f"Predicted Job Category: {prediction}", "success")
            else:
                flash("Resume appears empty or unreadable.", "warning")

        except Exception as e:
            flash(f"Error processing file: {str(e)}", "danger")

    return render_template('index.html', prediction=prediction, resume_content=resume_content)


if __name__ == '__main__':
    app.run(debug=True)
