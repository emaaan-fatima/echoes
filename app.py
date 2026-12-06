import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

ART = "backend/artifacts"
FEATURES = ["danceability", "energy", "valence", "acousticness",
            "instrumentalness", "tempo", "loudness"]

# ---------- Palette ----------
CREAM, SAGE, LAVENDER = "#FBF6EC", "#9CAF88", "#CDBBE0"
PINK, MAUVE, BURGUNDY = "#E58AA5", "#B07A93", "#7A2E4A"
TEXT, CARD = "#F3E9DC", "#2A1B25"

CLUSTER_NAMES = {0: "Upbeat & Danceable", 1: "Calm & Instrumental",
                2: "Soft & Acoustic", 3: "Driving Instrumental",
                4: "Loud & Intense"}
CLUSTER_DESC = {
    0: "Upbeat, danceable and positive songs (forro, salsa, kids' music).",
    1: "Very quiet, acoustic and mostly instrumental (new-age, sleep, ambient).",
    2: "Soft, acoustic, vocal-led songs with a mellow mood (tango, cantopop).",
    3: "Energetic, mostly instrumental tracks with a steady drive (techno, study music).",
    4: "Loud, fast and intense songs (metal, hardstyle).",
}
CLUSTER_COLORS = {CLUSTER_NAMES[0]: PINK, CLUSTER_NAMES[1]: SAGE,
                CLUSTER_NAMES[2]: "#B9A3D6", CLUSTER_NAMES[3]: MAUVE,
                CLUSTER_NAMES[4]: "#D6456E"}

PRESETS = {
    "Calm and acoustic": {"danceability": 0.45, "energy": 0.25, "valence": 0.35,
                        "acousticness": 0.85, "instrumentalness": 0.05,
                        "tempo": 100.0, "loudness": -15.0},
    "Party and dance": {"danceability": 0.80, "energy": 0.80, "valence": 0.75,
                        "acousticness": 0.10, "instrumentalness": 0.00,
                        "tempo": 120.0, "loudness": -5.0},
    "Sad and slow": {"danceability": 0.40, "energy": 0.30, "valence": 0.15,
                    "acousticness": 0.60, "instrumentalness": 0.02,
                    "tempo": 85.0, "loudness": -11.0},
    "Workout and high energy": {"danceability": 0.60, "energy": 0.90, "valence": 0.50,
                                "acousticness": 0.05, "instrumentalness": 0.01,
                                "tempo": 140.0, "loudness": -4.0},
    "Focus and instrumental": {"danceability": 0.50, "energy": 0.45, "valence": 0.30,
                            "acousticness": 0.40, "instrumentalness": 0.85,
                            "tempo": 110.0, "loudness": -12.0},
}

st.set_page_config(page_title="Echoes", page_icon="🎧", layout="wide")
st.markdown(f"""
<style>
h1, h2, h3 {{ color: {PINK}; }}
.stButton > button {{ background-color: {PINK}; color: #1C1218;
                    border: none; border-radius: 10px; font-weight: 600; }}
.stButton > button:hover {{ background-color: {LAVENDER}; color: #1C1218; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    songs = pd.read_csv(f"{ART}/songs_clustered.csv")
    scaler = joblib.load(f"{ART}/scaler.joblib")
    kmeans = joblib.load(f"{ART}/kmeans.joblib")
    pca = joblib.load(f"{ART}/pca.joblib")
    X = scaler.transform(songs[FEATURES])
    songs["label"] = songs["track_name"] + " - " + songs["artists"]
    songs["cluster_name"] = songs["cluster"].map(CLUSTER_NAMES)
    return songs, X, scaler, kmeans, pca


songs, X, scaler, kmeans, pca = load()

st.title("🎧 Echoes")
st.caption("Music discovery by sound: pick songs you love and find others that "
        "share their audio profile.")

if "favs" not in st.session_state:
    st.session_state.favs = []
if "custom" not in st.session_state:
    st.session_state.custom = []

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Your music")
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

    with st.expander("Song not in the dataset? Pick a vibe or genre"):
        vibe = st.selectbox("Vibe", list(PRESETS))
        if st.button("Add this vibe"):
            st.session_state.custom.append(PRESETS[vibe])
        genre = st.selectbox("Or a genre", sorted(songs["track_genre"].unique()))
        if st.button("Add genre average"):
            st.session_state.custom.append(
                songs[songs["track_genre"] == genre][FEATURES].mean().to_dict())

    n_rec = st.slider("Number of recommendations", 5, 30, 10)
    if st.button("Clear everything"):
        st.session_state.favs = []
        st.session_state.custom = []
        st.rerun()

favs = st.session_state.favs
custom = st.session_state.custom

if len(favs) == 0 and len(custom) == 0:
    st.info("Search for songs in the sidebar and add at least 3 favourites. "
            "Songs that are not in the dataset can be added as a vibe or genre.")
    st.stop()

# ---------------- Selected songs ----------------
if favs:
    st.subheader("Your favourites")
    st.dataframe(songs.loc[favs, ["track_name", "artists", "track_genre", "cluster_name"]])
if custom:
    st.subheader("Your vibes and genres")
    st.dataframe(pd.DataFrame(custom).round(2))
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
recs = songs.loc[top, ["track_name", "artists", "track_genre", "cluster_name"]].copy()
recs["similarity"] = sims[top].round(3)

raw_rows, clusters = [], []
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
    st.dataframe(recs)
with col2:
    st.subheader("Your music profile")
    feats01 = ["danceability", "energy", "valence", "acousticness", "instrumentalness"]
    comp = pd.DataFrame({"You": raw[feats01].mean(),
                        "Dataset average": songs[feats01].mean()})
    comp.index.name = "feature"
    comp_long = comp.reset_index().melt(id_vars="feature", var_name="who",
                                        value_name="value")
    bar = px.bar(comp_long, x="feature", y="value", color="who", barmode="group",
                                color_discrete_map={"You": PINK, "Dataset average": SAGE},
                height=320)
    bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color=TEXT, legend_title_text="", margin=dict(t=10, b=10))
    st.plotly_chart(bar)

    main_cluster = int(pd.Series(clusters).mode()[0])
    st.markdown(
                f"<div style='background:{CARD};color:{TEXT};padding:14px;border-radius:12px;"
        f"border-left:6px solid {PINK}'><b>Your taste leans: "
        f"{CLUSTER_NAMES[main_cluster]}</b><br>{CLUSTER_DESC[main_cluster]}</div>",
        unsafe_allow_html=True)

# ---------------- PCA map ----------------
st.subheader("Music map")
st.caption("Each dot is a song, placed by its audio features (PCA) and coloured by "
        "sound group. Your picks and recommendations are the larger markers.")


def pts(df, kind, size):
    d = df[["pc1", "pc2", "cluster_name", "label"]].copy()
    d["type"], d["size"] = kind, size
    return d


frames = [pts(songs.sample(6000, random_state=1), "Other songs", 4)]
if favs:
    frames.append(pts(songs.loc[favs], "Your favourites", 16))
if custom:
    cc = pca.transform(custom_scaled)
    cdf = pd.DataFrame({"pc1": cc[:, 0], "pc2": cc[:, 1],
                        "cluster_name": [CLUSTER_NAMES[c] for c in kmeans.predict(custom_scaled)],
                        "label": [f"Custom {i + 1}" for i in range(len(custom))]})
    cdf["type"], cdf["size"] = "Your vibes and genres", 16
    frames.append(cdf)
frames.append(pts(songs.loc[top], "Recommended", 12))

plot_df = pd.concat(frames, ignore_index=True)
fig = px.scatter(plot_df, x="pc1", y="pc2", color="cluster_name", symbol="type",
                size="size", size_max=14, hover_name="label", opacity=0.75,
                color_discrete_map=CLUSTER_COLORS,
                symbol_map={"Other songs": "circle", "Your favourites": "star",
                            "Recommended": "diamond", "Your vibes and genres": "cross"},
                height=560)
fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#241620",
                font_color=TEXT, legend_title_text="",
                xaxis_title="PC1", yaxis_title="PC2")
fig.update_xaxes(gridcolor="#3A2633")
fig.update_yaxes(gridcolor="#3A2633")
st.plotly_chart(fig)

st.caption("Recommendations use audio features only. They ignore lyrics, language "
        "and culture, so similar-sounding songs may still feel very different.")