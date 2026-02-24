import pandas as pd
import spacy
import warnings

# Suppress specific spaCy warnings
warnings.filterwarnings("ignore", message=r"\[W007\]")

def main():
    # 1. Load Resources
    print("Loading NLP model...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Model not found. Please run: python -m spacy download en_core_web_sm")
        return

    csv_file = "Reviews.csv"
    print(f"Reading data from {csv_file}...")
    
    try:
        # Read only necessary columns and a small chunk to be fast
        df = pd.read_csv(csv_file, nrows=500, usecols=["Id", "Score", "Summary", "Text"])
        df = df.dropna().sample(3) # Pick 3 random reviews
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # 2. Process & Print
    for i, row in df.iterrows():
        text = f"{row['Summary']}. {row['Text']}"
        doc = nlp(text)
        
        print("\n" + "="*80)
        print(f"REVIEW #{row['Id']} (Score: {row['Score']}/5)")
        print("-" * 80)
        print(f"TEXT: {text[:200]}..." if len(text) > 200 else f"TEXT: {text}")
        
        # Syntax
        print("\n--- SYNTAX (First 5 tokens) ---")
        print(f"{'TEXT':<15} {'LEMMA':<15} {'POS':<10} {'DEP':<10} {'HEAD'}")
        for token in doc[:5]:
            print(f"{token.text:<15} {token.lemma_:<15} {token.pos_:<10} {token.dep_:<10} {token.head.text}")
            
        # Semantics
        print("\n--- SEMANTICS ---")
        entities = [f"{ent.text} ({ent.label_})" for ent in doc.ents]
        print(f"Entities: {', '.join(entities) if entities else 'None'}")
        
        noun_chunks = [chunk.text for chunk in doc.noun_chunks]
        print(f"Key Phrases: {', '.join(noun_chunks[:5])}...")

        # Simple Sentiment
        pos_words = [t.text for t in doc if t.lemma_ in {'good', 'great', 'love', 'best', 'excellent'}]
        neg_words = [t.text for t in doc if t.lemma_ in {'bad', 'worst', 'hate', 'awful', 'terrible'}]
        print(f"Sentiment Keywords: Positive={pos_words}, Negative={neg_words}")

if __name__ == "__main__":
    main()
