# Tests the complete movie recommendation pipeline and displays the top 5 recommendations for a sample user and movie.

import pandas as pd

from recommendation import (
    build_rating_matrix,
    get_similar_movies,
    rank_recommendations
)

# Load datasets
ratings = pd.read_csv("dataset/ratings.csv")
movies = pd.read_csv("dataset/movies.csv")

# Select user and movie
user_id = 1
movie_id = 1

# Build rating matrix
rating_matrix, unique_movie_ids, movie_index, user_index = (
    build_rating_matrix(ratings)
)

# Find 20 similar movies
similar_movies = get_similar_movies(
    user_id=user_id,
    movie_id=movie_id,
    ratings=ratings,
    movies=movies,
    rating_matrix=rating_matrix,
    unique_movie_ids=unique_movie_ids,
    movie_index=movie_index,
    user_index=user_index,
    top_n=20
)

# Rank them using predicted ratings
top_recommendations = rank_recommendations(
    user_id=user_id,
    recommendations=similar_movies,
    top_n=5
)

print("\nTop 5 Movie Recommendations\n")

print(top_recommendations[
    ["movieId", "title", "similarity_score", "predicted_rating"]
].to_string(index=False))