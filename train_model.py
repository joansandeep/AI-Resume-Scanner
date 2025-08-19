import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from preprocess import clean_text  # import your preprocessing

# === 1. Load dataset ===
data_path = "UpdatedResumeDataSet.csv"  # Or path to your CSV
df = pd.read_csv(data_path)

# Clean text if needed
if 'Cleaned_Resume' not in df.columns:
    print("🧹 Cleaning resume text...")
    df['Cleaned_Resume'] = df['Resume'].apply(clean_text)

# === 2. Remove underrepresented classes ===
print("\n📊 Category counts BEFORE filtering:")
print(df['Category'].value_counts())

counts = df['Category'].value_counts()
df = df[df['Category'].isin(counts[counts >= 2].index)]

print("\n📊 Category counts AFTER filtering:")
print(df['Category'].value_counts())

# === 3. Split inputs/labels ===
X = df['Cleaned_Resume']
y = df['Category']

# === 4. Train/test split (safe stratify) ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === 5. TF-IDF Vectorizer ===
vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# === 6. Train chosen model ===
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# === 7. Evaluation ===
y_pred = model.predict(X_test_vec)
print("\n✅ Model: MultinomialNB")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# === 8. Save model & vectorizer ===
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Saved model.pkl and vectorizer.pkl")

# === 9. Optional model comparisons ===
def evaluate_model(clf, name):
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"\n🔹 {name} - Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

print("\n📊 Comparing with other models:")
evaluate_model(LogisticRegression(max_iter=2000), "Logistic Regression")
evaluate_model(RandomForestClassifier(n_estimators=200, random_state=42), "Random Forest")
evaluate_model(LinearSVC(), "Linear SVC")
