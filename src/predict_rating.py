# Loads the saved Linear Regression model and predicts a rating for a given user and movie.

import joblib
import pandas as pd

# Load saved model and supporting data
model_data = joblib.load("models/movie_rating_model.joblib")

model = model_data["model"]
user_mean = model_data["user_mean"]
movie_mean = model_data["movie_mean"]
global_mean = model_data["global_mean"]


def predict_rating(user_id, movie_id):

    # Get user and movie average ratings
    user_avg = user_mean.get(user_id, global_mean)
    movie_avg = movie_mean.get(movie_id, global_mean)

    input_data = pd.DataFrame({
        "user_mean": [user_avg],
        "movie_mean": [movie_avg]
    })

    # Predict the rating
    predicted_rating = model.predict(input_data)[0]

    # Keep prediction within valid rating range
    predicted_rating = max(0.5, min(5, predicted_rating))

    return predicted_rating

if __name__ == "__main__":
    rating = predict_rating(1, 3114)
    print("Predicted Rating:", round(rating, 2))