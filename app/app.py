"""
CinePredict - Main Streamlit Application

Provides the main Movie Rating Prediction interface, allowing users to
select a MovieLens user and movie and predict their expected rating
using the trained Linear Regression model.

Also serves as the main entry point for navigating the application.
"""


import streamlit as st
import pandas as pd
import joblib


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CinePredict | Movie Rating AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM STYLING ----------------
st.markdown("""
<style>
    .stApp {
        background: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263244;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -1px;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 8px;
        margin-bottom: 28px;
    }

    .section-label {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .movie-card {
        background: linear-gradient(135deg, #172033, #111827);
        border: 1px solid #293548;
        border-radius: 18px;
        padding: 24px;
        margin-top: 10px;
        margin-bottom: 20px;
    }

    .movie-title {
        color: #f8fafc;
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .movie-genres {
        color: #94a3b8;
        font-size: 0.95rem;
    }

    .rating-card {
        background: linear-gradient(135deg, #172b3f, #142033);
        border: 1px solid #31516b;
        border-radius: 18px;
        padding: 28px;
        text-align: center;
        margin-top: 12px;
    }

    .rating-label {
        color: #94a3b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    .rating-value {
        color: #67e8f9;
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1.3;
    }

    .rating-caption {
        color: #94a3b8;
        font-size: 0.9rem;
    }

    .info-card {
        background: #111827;
        border: 1px solid #263244;
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 10px;
    }

    .info-label {
        color: #94a3b8;
        font-size: 0.8rem;
    }

    .info-value {
        color: #f8fafc;
        font-size: 1.4rem;
        font-weight: 700;
        margin-top: 6px;
    }

    div.stButton > button {
        background: #0891b2;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-weight: 700;
        width: 100%;
    }

    div.stButton > button:hover {
        background: #06b6d4;
        color: white;
        border: none;
    }

    [data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #263244;
        padding: 18px;
        border-radius: 14px;
    }

    hr {
        border-color: #263244;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL AND DATA ----------------
@st.cache_resource
def load_model_data():
    return joblib.load("models/movie_rating_model.joblib")


@st.cache_data
def load_ratings():
    return pd.read_csv("dataset/ratings.csv")


@st.cache_data
def load_movies():
    return pd.read_csv("dataset/movies.csv")


model_data = load_model_data()

model = model_data["model"]
user_mean = model_data["user_mean"]
movie_mean = model_data["movie_mean"]
global_mean = model_data["global_mean"]

ratings = load_ratings()
movies = load_movies()


# ---------------- STATISTICS ----------------
user_rating_counts = ratings.groupby("userId").size()
user_averages = ratings.groupby("userId")["rating"].mean()

movie_rating_counts = ratings.groupby("movieId").size()
movie_averages = ratings.groupby("movieId")["rating"].mean()

movie_title_map = dict(
    zip(movies["movieId"], movies["title"])
)


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## 🎬 CinePredict")
    st.caption("Movie Rating Intelligence")
    st.divider()

    st.markdown("### User Selection")

    user_sort = st.selectbox(
        "Sort users by",
        [
            "User ID",
            "Highest Average Rating",
            "Most Ratings"
        ],
        key="predictor_user_sort"
    )

    if user_sort == "Highest Average Rating":
        user_ids = user_averages.sort_values(
            ascending=False
        ).index.tolist()

    elif user_sort == "Most Ratings":
        user_ids = user_rating_counts.sort_values(
            ascending=False
        ).index.tolist()

    else:
        user_ids = sorted(user_averages.index.tolist())

    selected_user = st.selectbox(
        "Search or choose a MovieLens User",
        options=user_ids,
        format_func=lambda uid: (
            f"User {uid} | "
            f"Avg: {user_averages[uid]:.2f} | "
            f"{user_rating_counts.get(uid, 0)} ratings"
        ),
        index=None,
        placeholder="Select a MovieLens User...",
        key="selected_user"
    )

    st.caption(
        "MovieLens uses anonymous user IDs. "
        "These IDs do not represent real names."
    )

    st.divider()

    st.markdown("### Movie Selection")

    movie_sort = st.selectbox(
        "Sort movies by",
        [
            "Alphabetical",
            "Most Rated",
            "Highest Average Rating"
        ],
        key="predictor_movie_sort"
    )

    if movie_sort == "Most Rated":
        movie_options = movie_rating_counts.sort_values(
            ascending=False
        ).index.tolist()

    elif movie_sort == "Highest Average Rating":
        movie_options = movie_averages.sort_values(
            ascending=False
        ).index.tolist()

    else:
        movie_options = movies.sort_values("title")[
            "movieId"
        ].tolist()

    selected_movie = st.selectbox(
        "Search or choose a movie",
        options=movie_options,
        format_func=lambda movie_id: movie_title_map[movie_id],
        index=None,
        placeholder="Search or select a movie...",
        key="predictor_movie"
    )

    st.caption(
        "Open the dropdown and type a movie title to search."
    )

    st.divider()

    predict_button = st.button(
        "✨ Predict Rating",
        use_container_width=True,
        disabled=(
            selected_user is None or selected_movie is None
        )
    )

    st.caption("Powered by Scikit-learn Linear Regression")

    st.divider()

    st.markdown("### Built by")
    st.markdown("**Syam Prasad**")
    st.caption("github.com/Syamprasad1212")


# ---------------- MAIN PAGE ----------------
st.markdown(
    '<div class="main-title">Movie Rating Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover how a user might rate a movie using machine learning.'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- SELECTED MOVIE ----------------
st.markdown(
    '<div class="section-label">Selected Movie</div>',
    unsafe_allow_html=True
)

if selected_movie is not None:

    movie_row = movies[
        movies["movieId"] == selected_movie
    ]

    if not movie_row.empty:
        movie_row = movie_row.iloc[0]

        movie_title = movie_row["title"]
        movie_genres = movie_row["genres"]

        st.markdown(f"""
        <div class="movie-card">
            <div class="movie-title">{movie_title}</div>
            <div class="movie-genres">🎭 {movie_genres}</div>
        </div>
        """, unsafe_allow_html=True)

else:
    st.info("Select a movie from the sidebar to continue.")


# ---------------- PREDICTION RESULT ----------------
if predict_button:

    user_avg = user_mean.get(
        selected_user,
        global_mean
    )

    movie_avg = movie_mean.get(
        selected_movie,
        global_mean
    )

    input_data = pd.DataFrame([{
        "user_mean": user_avg,
        "movie_mean": movie_avg
    }])

    prediction = model.predict(input_data)[0]
    prediction = max(0.5, min(5.0, prediction))

    st.markdown(
        '<div class="section-label">Prediction Result</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.markdown(f"""
        <div class="rating-card">
            <div class="rating-label">Predicted Rating</div>
            <div class="rating-value">
                {prediction:.2f}
                <span style="font-size:1.4rem;color:#94a3b8;">
                    / 5
                </span>
            </div>
            <div class="rating-caption">
                Estimated rating for this user and movie
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-label">User Average</div>
            <div class="info-value">{user_avg:.2f} / 5</div>
        </div>

        <div class="info-card">
            <div class="info-label">Movie Average</div>
            <div class="info-value">{movie_avg:.2f} / 5</div>
        </div>
        """, unsafe_allow_html=True)

    st.progress(prediction / 5)

    st.caption(
        "This is a machine learning estimate, not an actual user rating."
    )

elif selected_user is not None and selected_movie is not None:

    st.info("Click Predict Rating to see the prediction.")


# ---------------- MODEL INFO ----------------
st.divider()

st.markdown("### About This Model")

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "Linear Regression")
col2.metric("MAE", "0.686")
col3.metric("RMSE", "0.897")

st.caption(
    "Model trained on MovieLens ratings. "
    "MAE and RMSE are measured on the held-out test set."
)
