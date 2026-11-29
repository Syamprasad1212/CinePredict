# Trains a Random Forest Regressor as an alternative model for movie rating prediction.

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


# 1. Load dataset
ratings = pd.read_csv("dataset/ratings.csv")


# 2. Split dataset
train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)


# 3. Calculate averages using training data only
global_mean = train_data["rating"].mean()

user_mean = train_data.groupby("userId")["rating"].mean()

movie_mean = train_data.groupby("movieId")["rating"].mean()


# 4. Create features
def create_features(data):

    features = pd.DataFrame(index=data.index)

    features["user_mean"] = (
        data["userId"].map(user_mean).fillna(global_mean)
    )

    features["movie_mean"] = (
        data["movieId"].map(movie_mean).fillna(global_mean)
    )

    return features


# 5. Prepare X and y
X_train = create_features(train_data)
X_test = create_features(test_data)

y_train = train_data["rating"]
y_test = test_data["rating"]


# 6. Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# 7. Predict ratings
predictions = model.predict(X_test)


# 8. Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5


# 9. Display results
print("Random Forest Results")

print("Mean Absolute Error:", mae)

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)
