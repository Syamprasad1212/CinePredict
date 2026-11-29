# Explores the MovieLens dataset to understand its structure, distributions, and rating patterns.

import pandas as pd
ratings = pd.read_csv('dataset/ratings.csv')
movies = pd.read_csv('dataset/movies.csv')

print("Ratings Dataset:",ratings.head())
print("Movies Dataset:",movies.head())

print("ratings Shape:",ratings.shape)
print("movies Shape:",movies.shape)

print("Missing values in Ratings Dataset:",ratings.isnull().sum())
print("Missing values in Movies Dataset:",movies.isnull().sum())