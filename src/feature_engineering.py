import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def run_feature_engineering():
    # Path resolution
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    input_path = os.path.join(data_dir, 'cleaned_data.csv')

    # Load data
    df = pd.read_csv(input_path).dropna(subset=['Clean_Text'])

    # 1. Bag of Words (BoW)
    bow_vectorizer = CountVectorizer()
    X_bow = bow_vectorizer.fit_transform(df['Clean_Text'])

    # 2. TF-IDF Representation
    tfidf_vectorizer = TfidfVectorizer()
    X_tfidf = tfidf_vectorizer.fit_transform(df['Clean_Text'])

    # 3. N-Grams (Bigrams: sequences of 2 words)
    ngram_vectorizer = CountVectorizer(ngram_range=(2, 2))
    X_ngram = ngram_vectorizer.fit_transform(df['Clean_Text'])

    # --- Analysis for Report: Top Distinguishing Features ---
    # Extract words with highest IDF scores (most unique to categories)
    features = tfidf_vectorizer.get_feature_names_out()
    # Sort features by IDF score
    indices = np.argsort(tfidf_vectorizer.idf_)[::-1]
    top_n = 10
    top_features = [features[i] for i in indices[:top_n]]

    print(f"✅ Feature Engineering Complete.")
    print(f"📊 Vocabulary Size: {len(features)}")
    print(f"🔝 Top Unique Terms for Analysis: {top_features}")
    
    return X_tfidf, df['Category']

if __name__ == "__main__":
    run_feature_engineering()