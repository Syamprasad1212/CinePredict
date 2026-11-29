# Trains a Linear Regression model using user and movie average ratings to predict movie ratings.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression

#Load dataset
ratings=pd.read_csv('dataset/ratings.csv')

#Split dataset
train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

#avg using training data only

global_mean=train_data['rating'].mean()

user_mean=train_data.groupby('userId')['rating'].mean()

movie_mean=train_data.groupby('movieId')['rating'].mean()

def create_features(data):
    features = pd.DataFrame(index=data.index)

    features['user_mean']=(data['userId'].map(user_mean).fillna(global_mean))

    features['movie_mean']=(data['movieId'].map(movie_mean).fillna(global_mean))

    return features

X_train=create_features(train_data)
X_test=create_features(test_data)

y_train=train_data['rating']
y_test=test_data['rating']

#train linear regression model
model=LinearRegression()
model.fit(X_train,y_train)

#make predictions
y_pred=model.predict(X_test)

#evaluate the model
mse=mean_squared_error(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
rmse=mse**0.5

print(f"Mean Squared Error: {mse}")
print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")

print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)