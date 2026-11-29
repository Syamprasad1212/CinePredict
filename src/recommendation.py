# Finds similar movies using cosine similarity, excludes already-rated movies, and ranks recommendations using predicted ratings.


import numpy as np
import pandas as pd
from predict_rating import predict_rating


def build_rating_matrix(ratings):

    # Get unique movie and user IDs
    unique_movie_ids = np.sort(ratings["movieId"].unique())
    unique_user_ids = np.sort(ratings["userId"].unique())

    # Create ID-to-index mappings
    movie_index = {
        movie_id: index
        for index, movie_id in enumerate(unique_movie_ids)
    }

    user_index = {
        user_id: index
        for index, user_id in enumerate(unique_user_ids)
    }

    # Initialize movie-user rating matrix
    rating_matrix = np.zeros(
        (len(unique_movie_ids), len(unique_user_ids))
    )

    # Fill matrix with ratings
    movie_positions = ratings["movieId"].map(movie_index).to_numpy()
    user_positions = ratings["userId"].map(user_index).to_numpy()

    rating_matrix[movie_positions, user_positions] = (
        ratings["rating"].to_numpy()
    )

    return rating_matrix, unique_movie_ids, movie_index, user_index


def get_similar_movies(
    user_id,
    movie_id,
    ratings,
    movies,
    rating_matrix,
    unique_movie_ids,
    movie_index,
    user_index,
    top_n=20
):

    # Check whether user exists
    if user_id not in user_index:
        raise ValueError("User ID not found in ratings dataset.")

    # Check whether movie has rating history
    if movie_id not in movie_index:
        raise ValueError("Selected movie has no rating history.")

    # Get selected movie's vector
    target_index = movie_index[movie_id]
    target_vector = rating_matrix[target_index]

    # Calculate dot products
    dot_products = rating_matrix @ target_vector

    # Calculate vector magnitudes
    magnitudes = np.linalg.norm(rating_matrix, axis=1)
    target_magnitude = np.linalg.norm(target_vector)

    denominators = magnitudes * target_magnitude

    # Calculate cosine similarity
    similarities = np.divide(
        dot_products,
        denominators,
        out=np.zeros_like(dot_products),
        where=denominators != 0
    )

    # Exclude selected movie
    similarities[target_index] = -1

    # Exclude movies already rated by this user
    rated_movie_ids = ratings.loc[
        ratings["userId"] == user_id,
        "movieId"
    ].to_numpy()

    rated_indices = [
        movie_index[mid]
        for mid in rated_movie_ids
        if mid in movie_index
    ]

    similarities[rated_indices] = -1

    # Get candidate movie indices
    top_indices = np.argsort(similarities)[::-1]

    # Keep only valid positive similarities
    top_indices = [
        index for index in top_indices
        if similarities[index] > 0
    ][:top_n]

    # Get corresponding movie IDs
    similar_ids = unique_movie_ids[top_indices]
    similar_scores = similarities[top_indices]

    # Create result DataFrame
    result = movies[
        movies["movieId"].isin(similar_ids)
    ].copy()

    result = (
        result.set_index("movieId")
        .loc[similar_ids]
        .reset_index()
    )

    result["similarity_score"] = similar_scores

    return result


def rank_recommendations(user_id, recommendations, top_n=5):

    recommendations = recommendations.copy()

    # Predict ratings for all candidate movies
    recommendations["predicted_rating"] = [
        predict_rating(user_id, movie_id)
        for movie_id in recommendations["movieId"]
    ]

    # Sort by predicted rating
    recommendations = recommendations.sort_values(
        by=["predicted_rating", "similarity_score"],
        ascending=False
    )

    return recommendations.head(top_n).reset_index(drop=True)