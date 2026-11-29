# 🎬 CinePredict – Movie Rating Prediction & Recommendation System

CinePredict is a machine learning-based movie rating prediction and recommendation application built using Python, Pandas, NumPy, Scikit-learn, and Streamlit.

The project combines two functionalities:

1. **Movie Rating Prediction:** Estimates how a selected MovieLens user might rate a particular movie using a trained Linear Regression model.
2. **Movie Recommendation System:** Finds movies similar to a selected movie using cosine similarity and ranks them using predicted ratings.

The application provides an interactive interface where users can select MovieLens users and movies, predict ratings, and discover relevant movie recommendations.

---

## 📌 Project Overview

MovieLens contains user ratings for thousands of movies. CinePredict uses this data to explore how machine learning can estimate movie ratings and how similarity-based techniques can help discover movies.

Instead of relying on a single recommendation technique, the project combines:

- Statistical analysis of user and movie ratings.
- Machine learning-based rating prediction.
- Item-based collaborative filtering using cosine similarity.
- A Streamlit interface for interactive predictions and recommendations.

## Application Screenshots

### Rating Predictor
![Rating Predictor](Screenshots/Cinepredict_Home_page.png)

### Movie Recommendations
![Movie Recommendations](Screenshots/Movie-recommendations.png)

### User Rating prediction
![Rating prediction](Screenshots/User_rating_prediction.png)

### About Project
![About Section](Screenshots\Movie_recommendations_based_user&Movie.png)

### Key Features

- Predict estimated ratings for selected users and movies.
- Recommend the top 5 similar movies.
- Use cosine similarity to measure movie-to-movie similarity.
- Rank candidate recommendations using predicted ratings.
- Exclude movies that the selected user has already rated.
- Search users and movies through interactive dropdowns.
- Sort users by ID, average rating, or number of ratings.
- Sort movies alphabetically, by rating count, or by average rating.
- Display model evaluation metrics.
- Interactive and user-friendly Streamlit application.

---

## 🗂️ Dataset

This project uses the **MovieLens ml-latest-small dataset**.

The dataset contains:

| Dataset Information | Count |
|---|---:|
| Total ratings | 100,836 |
| Total movies | 9,742 |
| Unique users | 610 |

### Dataset Files

| File | Description |
|---|---|
| `ratings.csv` | Contains user IDs, movie IDs, ratings, and timestamps. |
| `movies.csv` | Contains movie IDs, titles, and genres. |
| `tags.csv` | Contains user-generated movie tags. |
| `links.csv` | Contains movie identifiers linked to external movie databases. |

### Rating Scale

MovieLens ratings range from **0.5 to 5.0**, in increments of 0.5.

The application uses MovieLens user IDs and movie IDs to identify records. These are dataset identifiers, not real user identities.

---

## ⚙️ Machine Learning Workflow

The project was developed through the following stages.

### 1. Data Loading and Exploration

Used Pandas and NumPy to:

- Load the MovieLens CSV files.
- Explore the dataset structure.
- Understand user and movie rating distributions.
- Calculate average ratings and rating counts.
- Identify the features useful for prediction.

### 2. Feature Engineering

The objective was to predict a rating using information about the selected user and movie.

Two features were selected:

**User Mean (`user_mean`)**

The average rating given by a particular user across movies in the training dataset.

**Movie Mean (`movie_mean`)**

The average rating received by a particular movie across users in the training dataset.

These two features provide information about a user's general rating behaviour and a movie's overall popularity or reception.

The model uses these features as input rather than directly using raw user IDs and movie IDs.

### 3. Train-Test Split

The dataset was divided into training and testing sets using Scikit-learn's `train_test_split()`.

- Training data: 80%
- Testing data: 20%
- Random state: 42

User and movie average features were calculated using the training data to avoid data leakage from the test set.

### 4. Baseline Models

Before selecting the final model, different prediction approaches were implemented and evaluated.

**Global Mean Baseline**

Predicts the same overall average rating for every user-movie combination.

**User-Movie Average Baseline**

Uses the average of the user's mean rating and the movie's mean rating.

These baselines provided reference points to evaluate whether machine learning could improve prediction performance.

### 5. Model Training

Two machine learning models were trained and evaluated:

- Linear Regression
- Random Forest Regressor

Both models used the same two input features:

- `user_mean`
- `movie_mean`

### 6. Model Evaluation

The models were evaluated using:

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual ratings and predicted ratings.

**Root Mean Squared Error (RMSE)**

Measures prediction error while giving larger errors more weight.

Lower values indicate better prediction performance.

### Model Comparison

| Model | MAE | RMSE |
|---|---:|---:|
| Linear Regression | **0.685834** | **0.897086** |
| User-Movie Average | 0.702318 | 0.905468 |
| Random Forest | 0.738594 | 0.972679 |
| Global Mean | 0.831591 | 1.048841 |

### Why Was Linear Regression Selected?

Linear Regression achieved the lowest MAE and RMSE among the evaluated approaches.

Compared with the other models:

- It performed better than the Global Mean baseline.
- It improved on the User-Movie Average baseline.
- It achieved better results than the Random Forest model on the test set.

Therefore, Linear Regression was selected as the final prediction model.

The choice was based on measured performance on the held-out test data rather than model complexity or popularity.

### 7. Model Saving

After selecting Linear Regression, the trained model and supporting rating statistics were saved using Joblib.

The saved model contains:

- Trained Linear Regression model.
- User average ratings.
- Movie average ratings.
- Global average rating.

This allows the Streamlit application to load the trained model without training it again every time the application starts.

---

## ⭐ Movie Rating Prediction

The Movie Rating Predictor estimates how a selected MovieLens user might rate a selected movie.

### How It Works

1. Select a MovieLens user.
2. Select a movie.
3. Click **Predict Rating**.
4. The application retrieves the user's average rating.
5. It retrieves the movie's average rating.
6. These two values are passed to the trained Linear Regression model.
7. The model generates a predicted rating.
8. The prediction is constrained to the MovieLens rating range of 0.5 to 5.0.

### Prediction Process

The model receives the following input:

```python
input_data = pd.DataFrame([{
    "user_mean": user_avg,
    "movie_mean": movie_avg
}])

prediction = model.predict(input_data)[0]
```

The prediction is an estimate, not an actual rating submitted by the user.

### Handling Unknown Users or Movies

If a user or movie is not present in the model's saved rating statistics, the application uses the global average rating as a fallback for that feature.

This allows the prediction process to handle missing historical averages.

---

## 🎯 Movie Recommendation System

CinePredict also includes an item-based movie recommendation system.

It uses **cosine similarity** to identify movies with similar rating patterns.

### How It Works

The recommendation process follows these steps:

**Step 1: Create a Movie-User Rating Matrix**

A matrix is created where:

- Rows represent movies.
- Columns represent users.
- Values represent ratings given by users.

Movies without a rating from a particular user have a value of zero in the matrix.

**Step 2: Calculate Cosine Similarity**

Cosine similarity measures the similarity between two movie rating vectors.

It compares the rating patterns of movies across users.

A higher positive similarity score indicates more similar rating patterns.

**Step 3: Find Similar Movies**

After selecting a movie:

- The system calculates its similarity with other movies.
- The selected movie itself is excluded.
- Movies already rated by the selected user are excluded.
- Only positively similar movies are considered.

**Step 4: Generate Candidate Recommendations**

The system identifies the top 20 similar candidate movies based on cosine similarity.

**Step 5: Predict Ratings for Candidate Movies**

Each candidate movie is passed through the saved Linear Regression model.

The model estimates how the selected user might rate each candidate movie.

**Step 6: Rank Recommendations**

The candidate movies are sorted using:

1. Predicted rating – primary ranking criterion.
2. Similarity score – secondary ranking criterion.

Finally, the application displays the top 5 recommendations.

### Recommendation Pipeline

```text
Selected User + Selected Movie
              |
              v
     Movie-User Rating Matrix
              |
              v
       Cosine Similarity
              |
              v
     Find Similar Movies
              |
              v
 Exclude Already-Rated Movies
              |
              v
    Select Top 20 Candidates
              |
              v
   Predict Candidate Ratings
       Using Linear Regression
              |
              v
      Sort by Predicted Rating
              |
              v
       Display Top 5 Movies
```

### Why Combine Cosine Similarity and Linear Regression?

Both techniques solve different parts of the recommendation problem.

| Technique | Purpose |
|---|---|
| Cosine Similarity | Finds movies with similar rating patterns. |
| Linear Regression | Estimates the selected user's rating for candidate movies. |
| Ranking | Selects the top 5 candidates based on predicted ratings. |

Cosine similarity identifies relevant candidate movies, while Linear Regression helps rank those candidates using estimated ratings.

This creates a combined recommendation pipeline rather than relying only on similarity scores.

---

## 🖥️ Application Interface

The project uses Streamlit to provide an interactive interface.

### 1. Movie Rating Predictor

Users can:

- Search and select MovieLens users.
- Sort users by different criteria.
- Search and select movies.
- Sort movies by different criteria.
- Generate predicted ratings.
- View user and movie average ratings.
- View model evaluation metrics.

### 2. Movie Recommendations

Users can:

- Select a MovieLens user.
- Select a movie they are interested in.
- View the selected movie's average rating and rating count.
- Generate similar movie recommendations.
- View the top 5 recommended movies.
- Compare predicted ratings and similarity scores.

### 3. About Project

The About page provides information about the project's objective, dataset, machine learning workflow, model performance, and technologies.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations and similarity calculations |
| Scikit-learn | Machine learning model training and evaluation |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Git & GitHub | Version control and project hosting |

---

## 📁 Project Structure

```text
Movie-Rating-Prediction/
│
├── dataset/
│   ├── ratings.csv
│   ├── movies.csv
│   ├── tags.csv
│   └── links.csv
│
├── notebooks/
│
├── src/
│   ├── baseline_model.py
│   ├── user_movie_baseline.py
│   ├── prepare_features.py
│   ├── train_linear_regression.py
│   ├── train_random_forest.py
│   ├── compare_models.py
│   ├── save_model.py
│   ├── predict_rating.py
│   └── recommendation.py
│
├── models/
│   └── movie_rating_model.joblib
│
├── app/
│   ├── app.py
│   └── pages/
│       ├── 1_About_Project.py
│       └── 2_Movie_Recommendations.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Installation and Setup

Follow these steps to run CinePredict locally.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Folder

```bash
cd Movie-Rating-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

From the project root directory:

```bash
streamlit run app/app.py
```

The application will open in your browser.

---

## 📖 How to Use CinePredict

### To Predict a Movie Rating

1. Open the Movie Rating Predictor page.
2. Choose a user from the sidebar.
3. Search for and select a movie.
4. Click **Predict Rating**.
5. View the estimated rating and the supporting user/movie averages.

### To Get Movie Recommendations

1. Open the Movie Recommendations page.
2. Select a MovieLens user.
3. Select a movie.
4. Click **Generate Recommendations**.
5. Wait for the similarity and prediction calculations.
6. Explore the top 5 recommended movies along with their predicted ratings and similarity scores.

The application uses the same selected user across the prediction and recommendation pages.

---

## ❓ Frequently Asked Questions

### 1. Are the predicted ratings actual ratings given by users?

No. They are machine learning estimates generated using the trained Linear Regression model. They should not be interpreted as actual user-submitted ratings.

### 2. Why does the project use Linear Regression?

Linear Regression achieved the lowest MAE and RMSE among the models evaluated in this project. It was therefore selected based on the experimental results.

### 3. Why are only two features used for prediction?

The project uses user average rating and movie average rating to establish a simple, interpretable prediction model. These features capture general user rating behaviour and overall movie reception.

### 4. How does the recommendation system decide which movies to show?

It first identifies movies with similar rating patterns using cosine similarity. It then predicts ratings for the candidate movies and ranks them to display the top 5.

### 5. Why are movies already rated by the selected user excluded?

The recommendation system focuses on suggesting movies the selected user has not rated yet, rather than showing movies they have already interacted with.

### 6. Can I search for any movie?

The application currently works with the movies available in the MovieLens dataset used by the project. Movie selections and recommendations are based on this dataset.

### 7. What happens if a user or movie does not have historical rating information?

The prediction system uses the global average rating as a fallback when the corresponding user or movie average is unavailable.

### 8. Does the recommendation system directly predict similarity using Linear Regression?

No. Cosine similarity is used to find similar movies. Linear Regression is used separately to estimate ratings for the candidate movies.

### 9. Does the application train the model every time it starts?

No. The trained model is saved using Joblib and loaded by the application. Model training and evaluation are separate from normal application usage.

### 10. What do MAE and RMSE indicate?

They measure how far predicted ratings are from actual ratings on the test dataset. Lower values indicate smaller prediction errors.

---

## 🎯 Project Objective

The main objective of CinePredict was to understand and implement a complete practical machine learning workflow, from dataset exploration and feature engineering to model evaluation, model saving, prediction, and recommendation.

The project demonstrates how machine learning models and similarity-based techniques can be combined to build an interactive movie intelligence application.

---

## 👨‍💻 Author

**Syam Prasad**

B.Tech – Computer Science and Engineering

GitHub: [Syamprasad1212](https://github.com/Syamprasad1212)

LinkedIn: [Syam Prasad](https://www.linkedin.com/in/syam-vadarevula-2a959a303/)

---

⭐ If you find this project interesting, consider giving the repository a star!
