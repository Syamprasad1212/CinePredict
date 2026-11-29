
"""
About CinePredict

Provides an overview of the project, including its objectives, MovieLens
dataset, machine learning workflow, model evaluation results, recommendation
approach, and technologies used.
"""

import streamlit as st

st.set_page_config(
    page_title="About | CinePredict",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #e5e7eb;
}
.about-card {
    background: #111c30;
    border: 1px solid #293548;
    border-radius: 14px;
    padding: 22px;
    margin: 12px 0;
}
.muted {
    color: #94a3b8;
}
.highlight {
    color: #67e8f9;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


st.title("🎬 About CinePredict")

st.markdown(
    '<p class="muted">Understanding the project behind the predictions.</p>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.header("What is CinePredict?")

st.write("""
CinePredict is a Machine Learning-based movie rating prediction
project built using Python and Scikit-learn.

The current system predicts how a particular user might rate
a movie based on historical user and movie rating patterns.

Our goal is to develop this into a personalized movie
recommendation system.
""")

# Problem statement
st.header("🎯 Problem Statement")

st.markdown("""
Users watch movies with different preferences. A movie that one
person loves may not appeal to another.

CinePredict aims to estimate a user's potential rating for a movie
using historical rating information.
""")

# Dataset
st.header("📊 Dataset")

st.markdown("""
We use the **MovieLens ml-latest-small** dataset.

| Dataset information | Details |
|---|---:|
| Total ratings | 100,836 |
| Total movies | 9,742 |
| Dataset files | ratings.csv, movies.csv, tags.csv, links.csv |

The ratings dataset contains user IDs, movie IDs, ratings
and timestamps.
""")

# ML workflow
st.header("⚙️ How Does It Work?")

st.markdown("""
<div class="about-card">
<h4>1. Data Preparation</h4>
<p class="muted">
Load movie ratings and split the data into training and testing sets.
</p>
</div>

<div class="about-card">
<h4>2. Feature Engineering</h4>
<p class="muted">
Calculate two features: the average rating given by a user and
the average rating received by a movie.
</p>
</div>

<div class="about-card">
<h4>3. Model Training</h4>
<p class="muted">
Train a Linear Regression model using the two engineered features.
</p>
</div>

<div class="about-card">
<h4>4. Model Evaluation</h4>
<p class="muted">
Compare predictions against actual ratings using MAE and RMSE.
</p>
</div>

<div class="about-card">
<h4>5. Rating Prediction</h4>
<p class="muted">
Load the saved model and predict a rating for a selected user
and movie without retraining.
</p>
</div>
""", unsafe_allow_html=True)

# Algorithm
st.header("🧠 Machine Learning Algorithm")

st.subheader("Linear Regression")

st.write("""
Linear Regression learns the relationship between the user's
average rating, the movie's average rating and the actual rating.

These two averages are supplied as input features to estimate
the rating.
""")

# Results
st.header("📈 Model Evaluation")

st.write("We evaluated four approaches using the same train-test split.")

results = {
    "Model": [
        "Linear Regression",
        "User-Movie Average",
        "Random Forest",
        "Global Mean"
    ],
    "MAE": [0.685834, 0.702318, 0.738594, 0.831591],
    "RMSE": [0.897086, 0.905468, 0.972679, 1.048841]
}

import pandas as pd

st.dataframe(
    pd.DataFrame(results),
    hide_index=True,
    use_container_width=True
)

st.success(
    "Linear Regression was selected as the best-performing model "
    "among the four approaches evaluated."
)

# Technology stack
st.header("🛠️ Technology Stack")

st.markdown("""
- **Python** – Core programming language
- **Pandas** – Dataset handling
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine Learning
- **Joblib** – Model persistence
- **Streamlit** – Interactive web application
""")

# Future direction
st.header("🚀 What's Next?")

st.markdown("""
Our next development goal is to integrate a movie similarity-based
recommendation system using Cosine Similarity.

The combined system will:

1. Find movies similar to a selected movie.
2. Predict ratings for those movies for the selected user.
3. Rank similar movies using predicted ratings.
4. Display personalized movie recommendations.
""")

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
<h3>CinePredict</h3>
<p class="muted">Built by <b>https://github.com/Syamprasad1212</b></p>
<p class="muted">Machine Learning Project | Python & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
