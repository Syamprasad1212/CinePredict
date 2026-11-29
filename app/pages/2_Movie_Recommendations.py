"""
Movie Recommendation Page

Recommends movies based on cosine similarity between movie rating patterns.
Excludes movies already rated by the selected user and ranks the remaining
recommendations using predicted ratings from the trained ML model.

Displays the top 5 recommendations through the Streamlit interface.
"""


import streamlit as st
import pandas as pd
import sys
import os


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Movie Recommendations | CinePredict",
    page_icon="🎬",
    layout="wide"
)


# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(BASE_DIR)

sys.path.append(os.path.join(PROJECT_DIR, "src"))

from recommendation import (
    build_rating_matrix,
    get_similar_movies,
    rank_recommendations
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
        font-size: 2.3rem;
        font-weight: 750;
        color: #f8fafc;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 25px;
    }

    div.stButton > button {
        background: #0891b2;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background: #0e7490;
        color: white;
    }

    [data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #263244;
        padding: 15px;
        border-radius: 12px;
    }

    hr {
        border-color: #263244;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    ratings = pd.read_csv(
        os.path.join(PROJECT_DIR, "dataset", "ratings.csv")
    )

    movies = pd.read_csv(
        os.path.join(PROJECT_DIR, "dataset", "movies.csv")
    )

    return ratings, movies


@st.cache_resource
def load_rating_matrix(ratings):
    return build_rating_matrix(ratings)


ratings, movies = load_data()

rating_matrix, unique_movie_ids, movie_index, user_index = (
    load_rating_matrix(ratings)
)


# ---------------- CALCULATE STATISTICS ----------------
user_rating_counts = ratings.groupby("userId").size()
user_averages = ratings.groupby("userId")["rating"].mean()

movie_rating_counts = ratings.groupby("movieId").size()
movie_averages = ratings.groupby("movieId")["rating"].mean()

movie_title_map = dict(
    zip(movies["movieId"], movies["title"])
)


# ---------------- PAGE HEADER ----------------
st.markdown(
    '<div class="main-title">🎬 Movie Recommendations</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover movies similar to your selected movie, ranked using '
    'predicted ratings.'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## 🎯 Recommendation Settings")

st.sidebar.caption(
    "Select a MovieLens user and a movie to generate recommendations."
)


# ---------------- USER SORTING ----------------
user_sort_option = st.sidebar.selectbox(
    "Sort users by",
    [
        "User ID",
        "Highest Average Rating",
        "Most Ratings"
    ],
    key="recommendation_user_sort"
)

user_ids = sorted(user_index.keys())

if user_sort_option == "Highest Average Rating":
    user_ids = sorted(
        user_ids,
        key=lambda uid: user_averages.get(uid, 0),
        reverse=True
    )

elif user_sort_option == "Most Ratings":
    user_ids = sorted(
        user_ids,
        key=lambda uid: user_rating_counts.get(uid, 0),
        reverse=True
    )


# ---------------- USER SELECTOR ----------------
selected_user = st.sidebar.selectbox(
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

st.sidebar.caption(
    "MovieLens uses anonymous user IDs. These IDs do not represent real names."
)


# ---------------- MOVIE SORTING ----------------
movie_sort_option = st.sidebar.selectbox(
    "Sort movies by",
    [
        "Alphabetical",
        "Most Rated",
        "Highest Average Rating"
    ],
    key="recommendation_movie_sort"
)

if movie_sort_option == "Most Rated":

    movie_options = sorted(
        movie_rating_counts.index.tolist(),
        key=lambda mid: movie_rating_counts.get(mid, 0),
        reverse=True
    )

elif movie_sort_option == "Highest Average Rating":

    movie_options = sorted(
        movie_rating_counts.index.tolist(),
        key=lambda mid: movie_averages.get(mid, 0),
        reverse=True
    )

else:

    movie_options = sorted(
        movies["movieId"].tolist(),
        key=lambda mid: movie_title_map.get(mid, "").lower()
    )


# ---------------- MOVIE SELECTOR ----------------
selected_movie = st.sidebar.selectbox(
    "Search or choose a movie",
    options=movie_options,
    format_func=lambda movie_id: movie_title_map.get(
        movie_id,
        f"Movie {movie_id}"
    ),
    index=None,
    placeholder="Search or select a movie...",
    key="recommendation_movie"
)


# ---------------- USER INFORMATION ----------------
if selected_user is not None:

    st.sidebar.divider()
    st.sidebar.markdown("### 👤 Selected User")

    st.sidebar.metric(
        "Average Rating",
        f"{user_averages[selected_user]:.2f} / 5"
    )

    st.sidebar.metric(
        "Total Ratings",
        f"{user_rating_counts[selected_user]:,}"
    )


# ---------------- GENERATE BUTTON ----------------
generate_button = st.sidebar.button(
    "✨ Generate Recommendations",
    use_container_width=True,
    disabled=(
        selected_user is None or selected_movie is None
    )
)


# ---------------- SELECTED MOVIE PREVIEW ----------------
if selected_movie is not None:

    selected_movie_row = movies[
        movies["movieId"] == selected_movie
    ]

    if not selected_movie_row.empty:

        selected_movie_row = selected_movie_row.iloc[0]

        movie_title = selected_movie_row["title"]
        movie_genres = selected_movie_row["genres"]

        movie_average = movie_averages.get(
            selected_movie,
            0
        )

        movie_count = movie_rating_counts.get(
            selected_movie,
            0
        )

        st.markdown("### 🎥 Selected Movie")

        with st.container(border=True):

            st.subheader(movie_title)

            st.caption(f"Genres: {movie_genres}")

            col1, col2 = st.columns(2)

            col1.metric(
                "Average Rating",
                f"{movie_average:.2f} / 5"
            )

            col2.metric(
                "Total Ratings",
                f"{movie_count:,}"
            )


# ---------------- GENERATE RECOMMENDATIONS ----------------
if generate_button:

    st.session_state.pop("recommendations", None)

    with st.spinner(
        "Finding similar movies and predicting ratings..."
    ):

        try:

            similar_movies = get_similar_movies(
                user_id=selected_user,
                movie_id=selected_movie,
                ratings=ratings,
                movies=movies,
                rating_matrix=rating_matrix,
                unique_movie_ids=unique_movie_ids,
                movie_index=movie_index,
                user_index=user_index,
                top_n=20
            )

            if similar_movies.empty:

                top_recommendations = similar_movies

            else:

                top_recommendations = rank_recommendations(
                    user_id=selected_user,
                    recommendations=similar_movies,
                    top_n=5
                )

            st.session_state["recommendations"] = (
                top_recommendations
            )

            st.session_state["recommendation_result_user"] = (
                selected_user
            )

            st.session_state["recommendation_result_movie"] = (
                selected_movie
            )

        except ValueError as error:

            st.error(str(error))

        except Exception as error:

            st.error(
                f"Something went wrong while generating recommendations: {error}"
            )


# ---------------- DISPLAY RESULTS ----------------
if selected_user is None or selected_movie is None:

    st.info(
        "Choose a user and a movie from the sidebar to start generating recommendations."
    )

elif "recommendations" in st.session_state:

    result_user = st.session_state.get(
        "recommendation_result_user"
    )

    result_movie = st.session_state.get(
        "recommendation_result_movie"
    )

    if (
        result_user != selected_user
        or result_movie != selected_movie
    ):

        st.info(
            "Your selection has changed. Click Generate Recommendations "
            "to get updated results."
        )

    else:

        recommendations = st.session_state["recommendations"]

        st.divider()

        st.markdown("## 🏆 Top 5 Recommended Movies")

        if recommendations.empty:

            st.warning(
                "No similar unrated movies were found for this selection."
            )

        else:

            st.caption(
                "Movies are ranked by predicted rating. "
                "Similarity score indicates how closely each movie "
                "matches your selected movie."
            )

            for rank, (_, row) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                movie_title = row["title"]
                predicted_rating = row["predicted_rating"]
                similarity_score = row["similarity_score"]

                with st.container(border=True):

                    st.markdown(f"### {rank}. {movie_title}")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "⭐ Predicted Rating",
                        f"{predicted_rating:.2f} / 5"
                    )

                    col2.metric(
                        "🎯 Similarity Score",
                        f"{similarity_score:.3f}"
                    )


# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<div style='text-align:center; color:#64748b;'>"
    "CinePredict | Built by Syam Prasad"
    "</div>",
    unsafe_allow_html=True
)
