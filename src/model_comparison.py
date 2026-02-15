import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load the cleaned data
df = pd.read_csv('../data/cleaned_data.csv').dropna(subset=['Clean_Text'])

# Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df['Clean_Text'], df['Category'], test_size=0.2, random_state=42
)

# Feature Representation: TF-IDF
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Define the models to compare
models = {
    "Naive Bayes": MultinomialNB(),
    "SVM (Linear)": SVC(kernel='linear'),
    "Logistic Regression": LogisticRegression()
}

# Evaluate each model
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)
    print(f"\n--- {name} Results ---")
    print(classification_report(y_test, predictions))