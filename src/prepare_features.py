# Prepares user_mean and movie_mean features for training and evaluating machine learning models.

import pandas as pd

from sklearn.model_selection import train_test_split

#load dataset
ratings=pd.read_csv('dataset/ratings.csv')

#split dataset
train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

global_mean=train_data["rating"].mean()

user_mean=train_data.groupby("userId")["rating"].mean()

movie_mean=train_data.groupby("movieId")["rating"].mean()

#function to create features

def create_features(data):
    features=data[["userId","movieId"]].copy()

    features["user_mean"]=(
        data["userId"].map(user_mean).fillna(global_mean)
    )

    features["movie_mean"]=(
        data["movieId"].map(movie_mean).fillna(global_mean)
    )

    return features

X_train=create_features(train_data)
X_test=create_features(test_data)

y_train=train_data["rating"]
y_test=test_data["rating"]

#results

print("Training Features:",X_train.head())
print("Test Features:",X_test.head())

print("\nTraining Features Shape:",X_train.shape)
print("Test Features Shape:",X_test.shape)