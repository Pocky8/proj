import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score
import re

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Simple cleaning: lowercase, remove special chars
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def main():
    print("Loading data...")
    # Load a subset of data for speed
    try:
        df = pd.read_csv("Reviews.csv", nrows=5000, usecols=["Score", "Text"])
    except FileNotFoundError:
        print("Reviews.csv not found.")
        return

    df = df.dropna()

    # Create binary labels: 1 for Positive (Score > 3), 0 for Negative (Score <= 3)
    df['Sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)
    
    print(f"Data loaded: {len(df)} reviews")
    print(f"Positive samples: {sum(df['Sentiment'] == 1)}")
    print(f"Negative samples: {sum(df['Sentiment'] == 0)}")

    # Preprocessing
    print("Preprocessing text...")
    df['CleanText'] = df['Text'].apply(clean_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['CleanText'], df['Sentiment'], test_size=0.2, random_state=42
    )

    # Vectorization (TF-IDF)
    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # ANN Model (MLPClassifier)
    # Simple architecture: Input -> Hidden(100) -> Output
    print("Training ANN (MLPClassifier)...")
    ann = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42, verbose=True)
    ann.fit(X_train_tfidf, y_train)

    # Evaluation
    print("Evaluating model...")
    y_pred = ann.predict(X_test_tfidf)
    
    print("\n" + "="*50)
    print("ANN Classification Results")
    print("="*50)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    # Test with a custom sentence
    print("\n" + "="*50)
    print("Live Test")
    print("="*50)
    sample_texts = [
        "This product is amazing and I love the flavor!",
        "Terrible taste, waste of money.",
        "It was okay, not the best but edible."
    ]
    sample_vecs = vectorizer.transform([clean_text(t) for t in sample_texts])
    predictions = ann.predict(sample_vecs)
    
    for text, pred in zip(sample_texts, predictions):
        sentiment = "Positive" if pred == 1 else "Negative"
        print(f"Text: '{text}' -> Prediction: {sentiment}")

if __name__ == "__main__":
    main()
