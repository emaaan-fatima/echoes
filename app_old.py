# import numpy as np
# import pandas as pd
# import joblib
# import plotly.express as px
# import streamlit as st
# from sklearn.metrics.pairwise import cosine_similarity

# ART = "backend/artifacts"
# FEATURES = ["danceability", "energy", "valence", "acousticness",
#             "instrumentalness", "tempo", "loudness"]

# st.set_page_config(page_title="Echoes", layout="wide")


# @st.cache_data
# def load():
#     songs = pd.read_csv(f"{ART}/songs_clustered.csv")
#     scaler = joblib.load(f"{ART}/scaler.joblib")
#     X = scaler.transform(songs[FEATURES])
#     songs["label"] = songs["track_name"] + " - " + songs["artists"]
#     return songs, X


# songs, X = load()

# st.title("Echoes: music discovery")
# st.caption("Pick your favourite songs and get recommendations based on their audio features.")

# if "favs" not in st.session_state:
#     st.session_state.favs = []

# # ---- Sidebar: search and add songs ----
# with st.sidebar:
#     st.header("Add favourite songs")
#     q = st.text_input("Search by song or artist")
#     if q:
#         mask = songs["label"].str.contains(q, case=False, na=False)
#         results = songs[mask].head(50)
#         if len(results):
#             choice = st.selectbox("Results", results.index,
#                                   format_func=lambda i: songs.loc[i, "label"])
#             if st.button("Add to favourites") and choice not in st.session_state.favs:
#                 st.session_state.favs.append(choice)
#         else:
#             st.write("No matches.")
#     n_rec = st.slider("Number of recommendations", 5, 30, 10)
#     if st.button("Clear favourites"):
#         st.session_state.favs = []

# favs = st.session_state.favs

# if len(favs) == 0:
#     st.info("Search for songs in the sidebar and add at least 3 favourites.")
#     st.stop()

# # ---- Favourites ----
# st.subheader("Your favourites")
# st.dataframe(songs.loc[favs, ["track_name", "artists", "track_genre", "cluster"]],
#              use_container_width=True)

# # ---- Recommendations (cosine similarity to the average favourite) ----
# profile_vec = X[favs].mean(axis=0, keepdims=True)
# sims = cosine_similarity(profile_vec, X)[0]
# sims[favs] = -1
# top = np.argsort(sims)[::-1][:n_rec]
# recs = songs.loc[top, ["track_name", "artists", "track_genre", "cluster"]].copy()
# recs["similarity"] = sims[top].round(3)

# col1, col2 = st.columns(2)
# with col1:
#     st.subheader("Recommended for you")
#     st.dataframe(recs, use_container_width=True)
# with col2:
#     st.subheader("Your music profile")
#     prof = songs.loc[favs, FEATURES].mean()
#     dataset_avg = songs[FEATURES].mean()
#     # show the 0-1 features only so the bars share one scale
#     feats01 = ["danceability", "energy", "valence", "acousticness", "instrumentalness"]
#     comp = pd.DataFrame({"You": prof[feats01], "Dataset average": dataset_avg[feats01]})
#     st.bar_chart(comp)
#     main_cluster = int(songs.loc[favs, "cluster"].mode()[0])
#     st.write(f"Most of your favourites sit in **cluster {main_cluster}**.")

# # ---- PCA map ----
# st.subheader("Music map (PCA)")
# sample = songs.sample(6000, random_state=1)[["pc1", "pc2", "cluster", "label"]].copy()
# sample["type"] = "Other songs"
# fav_df = songs.loc[favs, ["pc1", "pc2", "cluster", "label"]].copy()
# fav_df["type"] = "Your favourites"
# rec_df = songs.loc[top, ["pc1", "pc2", "cluster", "label"]].copy()
# rec_df["type"] = "Recommended"
# plot_df = pd.concat([sample, fav_df, rec_df])
# plot_df["cluster"] = plot_df["cluster"].astype(str)
# fig = px.scatter(plot_df, x="pc1", y="pc2", color="cluster", symbol="type",
#                 hover_name="label", opacity=0.6, height=550)
# st.plotly_chart(fig, use_container_width=True)


import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

ART = "backend/artifacts"
FEATURES = ["danceability", "energy", "valence", "acousticness",
            "instrumentalness", "tempo", "loudness"]

st.set_page_config(page_title="Echoes", layout="wide")


@st.cache_data
def load():
    songs = pd.read_csv(f"{ART}/songs_clustered.csv")
    scaler = joblib.load(f"{ART}/scaler.joblib")
    kmeans = joblib.load(f"{ART}/kmeans.joblib")
    pca = joblib.load(f"{ART}/pca.joblib")
    X = scaler.transform(songs[FEATURES])
    songs["label"] = songs["track_name"] + " - " + songs["artists"]
    return songs, X, scaler, kmeans, pca


songs, X, scaler, kmeans, pca = load()

st.title("Echoes: music discovery")
st.caption("Pick your favourite songs and get recommendations based on their audio features.")

if "favs" not in st.session_state:
    st.session_state.favs = []
if "custom" not in st.session_state:
    st.session_state.custom = []

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Add favourite songs")
    q = st.text_input("Search by song or artist")
    if q:
        mask = songs["label"].str.contains(q, case=False, na=False, regex=False)
        results = songs[mask].head(50)
        if len(results):
            choice = st.selectbox("Results", results.index,
                                format_func=lambda i: songs.loc[i, "label"])
            if st.button("Add to favourites") and choice not in st.session_state.favs:
                st.session_state.favs.append(choice)
        else:
            st.write("No matches. This song may not be in the dataset.")

    with st.expander("Song not in the dataset? Describe it"):
        c = {
            "danceability": st.slider("Danceability", 0.0, 1.0, 0.5, key="c_dance"),
            "energy": st.slider("Energy", 0.0, 1.0, 0.5, key="c_energy"),
            "valence": st.slider("Valence (positivity)", 0.0, 1.0, 0.5, key="c_valence"),
            "acousticness": st.slider("Acousticness", 0.0, 1.0, 0.3, key="c_acoustic"),
            "instrumentalness": st.slider("Instrumentalness", 0.0, 1.0, 0.0, key="c_instr"),
            "tempo": st.slider("Tempo (BPM)", 40.0, 220.0, 120.0, key="c_tempo"),
            "loudness": st.slider("Loudness (dB)", -40.0, 0.0, -8.0, key="c_loud"),
        }
        if st.button("Add custom song"):
            st.session_state.custom.append(c)

    n_rec = st.slider("Number of recommendations", 5, 30, 10)
    if st.button("Clear everything"):
        st.session_state.favs = []
        st.session_state.custom = []
        st.rerun()

favs = st.session_state.favs
custom = st.session_state.custom

if len(favs) == 0 and len(custom) == 0:
    st.info("Search for songs in the sidebar and add at least 3 favourites. "
            "Songs that are not in the dataset can be described with the sliders.")
    st.stop()

# ---------------- Favourites ----------------
if favs:
    st.subheader("Your favourites")
    st.dataframe(songs.loc[favs, ["track_name", "artists", "track_genre", "cluster"]],
                use_container_width=True)
if custom:
    st.subheader("Your custom songs")
    st.dataframe(pd.DataFrame(custom).round(2), use_container_width=True)

if len(favs) + len(custom) < 3:
    st.warning("Recommendations work best with 3 or more songs.")

# ---------------- Taste vector and recommendations ----------------
parts = []
if favs:
    parts.append(X[favs])
if custom:
    custom_scaled = scaler.transform(pd.DataFrame(custom, columns=FEATURES))
    parts.append(custom_scaled)
profile_vec = np.vstack(parts).mean(axis=0, keepdims=True)

sims = cosine_similarity(profile_vec, X)[0]
if favs:
    sims[favs] = -1
top = np.argsort(sims)[::-1][:n_rec]
recs = songs.loc[top, ["track_name", "artists", "track_genre", "cluster"]].copy()
recs["similarity"] = sims[top].round(3)

# Raw feature values and clusters for everything the user picked
raw_rows = []
clusters = []
if favs:
    raw_rows.append(songs.loc[favs, FEATURES])
    clusters += songs.loc[favs, "cluster"].tolist()
if custom:
    raw_rows.append(pd.DataFrame(custom, columns=FEATURES))
    clusters += kmeans.predict(custom_scaled).tolist()
raw = pd.concat(raw_rows)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Recommended for you")
    st.dataframe(recs, use_container_width=True)
with col2:
    st.subheader("Your music profile")
    feats01 = ["danceability", "energy", "valence", "acousticness", "instrumentalness"]
    comp = pd.DataFrame({"You": raw[feats01].mean(),
                        "Dataset average": songs[feats01].mean()})
    st.bar_chart(comp)
    main_cluster = int(pd.Series(clusters).mode()[0])
    st.write(f"Most of your songs sit in **cluster {main_cluster}**.")

# ---------------- PCA map ----------------
st.subheader("Music map (PCA)")
sample = songs.sample(6000, random_state=1)[["pc1", "pc2", "cluster", "label"]].copy()
sample["type"] = "Other songs"

frames = [sample]
if favs:
    f = songs.loc[favs, ["pc1", "pc2", "cluster", "label"]].copy()
    f["type"] = "Your favourites"
    frames.append(f)
if custom:
    cc = pca.transform(custom_scaled)
    cdf = pd.DataFrame({"pc1": cc[:, 0], "pc2": cc[:, 1],
                        "cluster": kmeans.predict(custom_scaled),
                        "label": [f"Custom song {i + 1}" for i in range(len(custom))]})
    cdf["type"] = "Your custom songs"
    frames.append(cdf)
r = songs.loc[top, ["pc1", "pc2", "cluster", "label"]].copy()
r["type"] = "Recommended"
frames.append(r)

plot_df = pd.concat(frames, ignore_index=True)
plot_df["cluster"] = plot_df["cluster"].astype(str)
fig = px.scatter(plot_df, x="pc1", y="pc2", color="cluster", symbol="type",
                hover_name="label", opacity=0.6, height=550)
st.plotly_chart(fig, use_container_width=True)