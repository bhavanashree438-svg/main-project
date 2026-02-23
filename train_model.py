import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pickle

def main():
    print("Loading dataset...")
    df = pd.read_csv("Toxic_classification.csv")

    target_cols = ['toxic', 'severe_toxic', 'obscene',
                   'threat', 'insult', 'identity_hate']

    df['is_toxic'] = df[target_cols].max(axis=1)

    X = df['comment_text'].fillna(" ")
    y = df['is_toxic']

    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=3000,
                                 stop_words='english')

    X_vec = vectorizer.fit_transform(X).toarray()

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    print("Building model...")
    model = Sequential([
        Dense(128, activation='relu', input_shape=(3000,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("Training...")
    model.fit(X_train, y_train,
              epochs=3,
              batch_size=64,
              validation_split=0.2)

    print("Evaluating...")
    loss, acc = model.evaluate(X_test, y_test)
    print("Accuracy:", acc)

    print("Saving model...")
    model.save("toxic_comment_model.h5")

    with open("tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Training completed successfully!")

if __name__ == "__main__":
    main()
