# Predicts ratings using the average ratings of a user and a movie.

# Serves as a stronger baseline than the Global Mean model.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

ratings = pd.read_csv('dataset/ratings.csv')

# Split the data into training and testing sets
train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

# Calculate the global mean rating using the training data
global_mean = train_data['rating'].mean()

#avg rating given by each user
user_mean=train_data.groupby('userId')['rating'].mean()

#abg rating received by each movie
movie_mean=train_data.groupby('movieId')['rating'].mean()

predictions = []

for _,row in test_data.iterrows():
    user_id=row["userId"]
    movie_id=row["movieId"]

    user_avg=user_mean.get(user_id,global_mean)
    movie_avg=movie_mean.get(movie_id,global_mean)

    prediction=(user_avg+movie_avg)/2

    predictions.append(prediction)

#Evaluate

actual=test_data['rating']
mse=mean_squared_error(actual,predictions)
mae=mean_absolute_error(actual,predictions)
rmse=mse**0.5

print("User-Movie Baseline MAE:",mae)
print("User-Movie Baseline RMSE:",rmse)    