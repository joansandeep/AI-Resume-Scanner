import pickle
from preprocess import clean_text

# Load model and vectorizer
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Sample resume text for testing
test_resume = """
Food Technologist with 5 years of experience in quality control, product development,
and food safety. Skilled in HACCP, FSSAI compliance, and sensory evaluation.
"""

# Preprocess (same cleaning as training) and predict
cleaned_input = clean_text(test_resume)
features = vectorizer.transform([cleaned_input])

prediction = model.predict(features)[0]  # Single-label classification
print(f"✅ Model Test Prediction: {prediction}")
