import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

data = pd.read_csv("data.csv")

questions = data["question"].astype(str)
answers = data["answer"].astype(str)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

def load_model():
    return vectorizer, X, answers