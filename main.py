# ==========================================
# MUSIC RECOMMENDATION SYSTEM
# Content-Based Filtering
# ==========================================

import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

import joblib

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("spotify_songs.csv")

print(df.head())

print(df.info())

print(df.isnull().sum())

# ==========================================
# Data Cleaning
# ==========================================

df = df[['track_name',
         'track_artist',
         'playlist_genre']]

df.drop_duplicates(inplace=True)

df.fillna("", inplace=True)

# ==========================================
# Create Combined Feature
# ==========================================

df["combined"] = (
      df["track_name"]
    + " "
    + df["track_artist"]
    + " "
    + df["playlist_genre"]
)

# ==========================================
# TF-IDF Vectorization
# ==========================================

vectorizer = TfidfVectorizer(stop_words='english')

matrix = vectorizer.fit_transform(df["combined"])

# ==========================================
# Cosine Similarity
# ==========================================

similarity = cosine_similarity(matrix)

print(similarity.shape)

# ==========================================
# Recommendation Function
# ==========================================

def recommend(song):

    if song not in df["track_name"].values:
        print("Song Not Found")
        return

    index = df[df["track_name"] == song].index[0]

    scores = list(enumerate(similarity[index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:11]

    print("\nRecommended Songs\n")

    for i in scores:

        print(
            df.iloc[i[0]]["track_name"],
            "-",
            df.iloc[i[0]]["track_artist"]
        )

# ==========================================
# Save Model
# ==========================================

joblib.dump(similarity,
            "music_similarity.pkl")

joblib.dump(vectorizer,
            "tfidf_vectorizer.pkl")

print("Model Saved Successfully")

# ==========================================
# Test Recommendation
# ==========================================

recommend("Shape of You")
