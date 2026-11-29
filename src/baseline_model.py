# Implements a Global Mean baseline that predicts the overall average rating for every movie.

# Used as a simple benchmark to evaluate more advanced models.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

#loaad ratings 
ratings=pd.read_csv('dataset/ratings.csv')

train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

#cal average rating using training data only

global_mean=train_data['rating'].mean()

predictions = [global_mean] * len(test_data)

#actual ratings

actual_ratings = test_data['rating']

mae = mean_absolute_error(actual_ratings, predictions)
mse = mean_squared_error(actual_ratings, predictions)
rmse=mse ** 0.5

print("Training Average rating (Global Mean):", global_mean)
print("\n Baseline evalution")
print("Mean Absolute Error (MAE):", mae)
print("rmse:", rmse)