import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK tools are downloaded
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    text = text.lower() # Lowercasing
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Regex: Keep only letters
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words] # Stop-word removal
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words] # Lemmatization
    return " ".join(words)

# Load the filtered data
df = pd.read_csv('../data/sports_politics_data.csv')

print("Cleaning text...")
df['Clean_Text'] = df['Text'].apply(clean_text)

# Save the cleaned data
df.to_csv('../data/cleaned_data.csv', index=False)
print("Cleaned data saved to ../data/cleaned_data.csv")