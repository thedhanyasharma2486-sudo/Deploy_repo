import streamlit as st
import pandas as pd
import os

# Import backend logic
from main_model import recommend_by_user, recommend_by_mood, recommend_by_query

# ----------------------------------
# Streamlit Page Configuration
# ----------------------------------
st.set_page_config(
    page_title="Music Recommender System",
    layout="wide",
    page_icon="🎵"
)

st.title("🎧 Music Recommender System (Hindi + English Supported)")
st.markdown("### Enjoy personalized song recommendations by user, mood, or text search!")

st.sidebar.header("🔧 Controls")
mode = st.sidebar.selectbox(
    "Select Recommendation Mode",
    ["User recommendation", "Mood recommendation", "Search songs"]
)

# ----------------------------------
# Mode 1️⃣: User-Based Recommendation
# ----------------------------------
if mode == "User recommendation":
    st.subheader("🎯 User Based Recommendation")

    user_id = st.sidebar.number_input("Enter User ID (1–300)", min_value=1, max_value=300, value=1)
    k = st.sidebar.slider("Number of Recommendations", 1, 20, 10)

    if st.sidebar.button("Get Recommendations"):
        with st.spinner("Fetching recommendations..."):
            recs, song_audio_map = recommend_by_user(user_id, k)

        st.success("✅ Recommendations generated successfully!")
        for _, row in recs.iterrows():
            st.markdown(f"**🎵 {row['track_name']}** — *{row['artists']}*")
            sid = int(row["song_id"])
            audio_path = song_audio_map.get(str(sid)) or song_audio_map.get(sid)
            if audio_path and os.path.exists(audio_path):
                st.audio(audio_path)
            else:
                st.write("_No demo audio available for this song._")

# ----------------------------------
# Mode 2️⃣: Mood-Based Recommendation
# ----------------------------------
elif mode == "Mood recommendation":
    st.subheader("😊 Mood Based Recommendation")

    mood = st.sidebar.text_input(
        "Enter Mood (e.g. happy, sad, relax, energetic, खुश, उदास, शांत)",
        value="happy"
    )
    k = st.sidebar.slider("Number of Songs", 1, 20, 10)

    if st.sidebar.button("Get Mood Songs"):
        with st.spinner("Finding songs that match your mood..."):
            recs, song_audio_map = recommend_by_mood(mood, k)

        st.success(f"🎶 Showing top {k} songs for mood: **{mood}**")
        for _, row in recs.iterrows():
            st.markdown(f"**🎵 {row['track_name']}** — *{row['artists']}*")
            sid = int(row["song_id"])
            audio_path = song_audio_map.get(str(sid)) or song_audio_map.get(sid)
            if audio_path and os.path.exists(audio_path):
                st.audio(audio_path)
            else:
                st.write("_No demo audio available for this song._")

# ----------------------------------
# Mode 3️⃣: Text Search (Hindi + English)
# ----------------------------------
else:
    st.subheader("🔍 Search Songs (Hindi + English Supported)")

    query = st.sidebar.text_input(
        "Enter Song / Artist / Mood (e.g. 'romantic song', 'रोमांटिक गाना')",
        value=""
    )
    k = st.sidebar.slider("Number of Results", 1, 10, 5)

    if st.sidebar.button("Search"):
        if not query.strip():
            st.warning("⚠️ Please enter a search query.")
        else:
            with st.spinner("Searching..."):
                recs, song_audio_map = recommend_by_query(query, k)

            st.success(f"🎵 Showing top {k} results for query: **{query}**")
            for _, row in recs.iterrows():
                st.markdown(f"**🎶 {row['track_name']}** — *{row['artists']}*")
                sid = int(row["song_id"])
                audio_path = song_audio_map.get(str(sid)) or song_audio_map.get(sid)
                if audio_path and os.path.exists(audio_path):
                    st.audio(audio_path)
                else:
                    st.write("_No demo audio available for this song._")

# ----------------------------------
# Footer
# ----------------------------------
st.markdown("---")
st.caption("Developed by **Your Name** | Supports Hindi & English Search | 🎧 Powered by Machine Learning")
