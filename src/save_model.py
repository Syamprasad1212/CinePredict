# Saves the selected trained model and supporting user/movie averages using Joblib for later predictions.

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


# 1. Load dataset
ratings = pd.read_csv("dataset/ratings.csv")


# 2. Split dataset
train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)


# 3. Calculate averages using training data
global_mean = train_data["rating"].mean()

user_mean = train_data.groupby("userId")["rating"].mean()

movie_mean = train_data.groupby("movieId")["rating"].mean()


# 4. Prepare training features
X_train = pd.DataFrame(index=train_data.index)

X_train["user_mean"] = (
    train_data["userId"].map(user_mean).fillna(global_mean)
)

X_train["movie_mean"] = (
    train_data["movieId"].map(movie_mean).fillna(global_mean)
)

y_train = train_data["rating"]


# 5. Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)


# 6. Save model and required data
model_data = {
    "model": model,
    "user_mean": user_mean,
    "movie_mean": movie_mean,
    "global_mean": global_mean
}

os.makedirs("models", exist_ok=True)

joblib.dump(model_data, "models/movie_rating_model.joblib")

print("Model and supporting data saved successfully!")
print("Saved at: models/movie_rating_model.joblib")