import numpy as np
import pandas as pd
import pickle
import json
import os
from sklearn.metrics.pairwise import cosine_similarity

def load_resources():
    df = pd.read_csv("songs_demo.csv")
    with open("artifacts_demo.pkl", "rb") as f:
        artifacts = pickle.load(f)
    U = np.load("U_user.npy")
    V = np.load("V_item.npy")
    X_song_embed = np.load("X_song_embed.npy")
    with open("song_audio_map.json", "r") as f:
        song_audio_map = json.load(f)
    return df, artifacts, U, V, X_song_embed, song_audio_map


def recommend_by_user(user_id, k=10):
    df, artifacts, U, V, _, song_audio_map = load_resources()
    user_map = artifacts.get("user_map", {})
    if user_id not in user_map:
        recs = df.sort_values("popularity", ascending=False).head(k)
    else:
        uid = user_map[user_id]
        cf_scores = U[uid].dot(V.T)
        pop = df["popularity"].fillna(0).values
        pop = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)
        combined = 0.6 * cf_scores + 0.4 * pop
        idxs = combined.argsort()[::-1][:k]
        recs = df.iloc[idxs]
    return recs[["song_id", "track_name", "artists"]], song_audio_map


def recommend_by_mood(mood, k=10):
    df, _, _, _, _, song_audio_map = load_resources()
    mood = mood.lower()
    target_val, target_ener = 0.5, 0.5
    if any(w in mood for w in ["happy", "party", "energetic", "खुश", "मस्ती"]):
        target_val, target_ener = 0.8, 0.75
    elif any(w in mood for w in ["sad", "lonely", "दुखी", "उदास"]):
        target_val, target_ener = 0.2, 0.3
    elif any(w in mood for w in ["relax", "calm", "chill", "शांत"]):
        target_val, target_ener = 0.4, 0.25

    vals = df["valence"].fillna(0.5).astype(float).values
    ener = df["energy"].fillna(0.5).astype(float).values
    dist = (vals - target_val) ** 2 + (ener - target_ener) ** 2
    idxs = dist.argsort()[:k]
    recs = df.iloc[idxs]
    return recs[["song_id", "track_name", "artists"]], song_audio_map


def recommend_by_query(query, k=10):
    df, artifacts, _, _, X_song_embed, song_audio_map = load_resources()
    tfidf = artifacts["tfidf"]
    svd_txt = artifacts["svd_txt"]

    qv = tfidf.transform([query])
    qv = svd_txt.transform(qv)

    sims = cosine_similarity(qv, X_song_embed)[0]
    idxs = sims.argsort()[::-1][:k]
    recs = df.iloc[idxs]
    return recs[["song_id", "track_name", "artists"]], song_audio_map
