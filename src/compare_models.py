# Compares baseline and machine learning models using MAE and RMSE to identify the best-performing model.

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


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


X_train = create_features(train_data)
X_test = create_features(test_data)

y_train = train_data["rating"]
y_test = test_data["rating"]


# 5. Store model predictions
results = {}


# Global Mean Baseline
global_predictions = [global_mean] * len(test_data)

results["Global Mean"] = global_predictions


# User-Movie Average Baseline
user_movie_predictions = []

for _, row in test_data.iterrows():
    user_avg = user_mean.get(row["userId"], global_mean)
    movie_avg = movie_mean.get(row["movieId"], global_mean)

    prediction = (user_avg + movie_avg) / 2

    user_movie_predictions.append(prediction)

results["User-Movie Average"] = user_movie_predictions


# 6. Linear Regression
linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

results["Linear Regression"] = linear_predictions


# 7. Random Forest
random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

random_forest_predictions = random_forest_model.predict(X_test)

results["Random Forest"] = random_forest_predictions


# 8. Evaluate all models
comparison = []

for model_name, predictions in results.items():

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = mse ** 0.5

    comparison.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse
    })


# 9. Display comparison
comparison_df = pd.DataFrame(comparison)

comparison_df = comparison_df.sort_values(by="MAE")

print("\nModel Comparison Results\n")

print(comparison_df.to_string(index=False))
