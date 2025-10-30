import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import sys
import os
import matplotlib.pyplot as plt

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from backend.dataloader import load_data
from backend.utils import calculate_popularity, visualize_data, plot_top_recipes_bar, plot_cuisine_distribution, plot_common_ingredients
from backend.decision_tree import DecisionTreeModel

# Load data
@st.cache_data
def load_recipes():
    df = load_data()
    # Convert ingredients list to string for hashing
    df['ingredients_str'] = df['ingredients'].apply(lambda x: ','.join(x))
    return df

# Train model
@st.cache_resource
def train_model(df):
    # Prepare data for training
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['ingredients'].apply(lambda x: ' '.join(x)))
    le = LabelEncoder()
    y = le.fit_transform(df['recipe_name'])

    model = DecisionTreeModel()
    model.train_model(X, y)
    return model, vectorizer, le

# Main app
def main():
    st.title("Recipe Recommendation Dashboard")

    # Load data
    df = load_recipes()
    st.write("### Recipe Data Preview")
    st.dataframe(df.head())

    # Popularity chart
    st.write("### Recipe Popularity")
    popularity = calculate_popularity(df)
    fig, ax = plt.subplots()
    ax.pie(popularity.head(10).values, labels=popularity.head(10).index, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
    st.pyplot(fig)

    # Top 10 Recipes Bar Chart
    st.write("### Top 10 Recipes by Popularity")
    bar_fig = plot_top_recipes_bar(popularity)
    st.pyplot(bar_fig)

    # Cuisine Distribution
    st.write("### Cuisine Distribution")
    cuisine_fig = plot_cuisine_distribution(df)
    st.pyplot(cuisine_fig)

    # Most Common Ingredients
    st.write("### Most Common Ingredients")
    ingredients_fig = plot_common_ingredients(df)
    st.pyplot(ingredients_fig)

    # Train model
    model, vectorizer, le = train_model(df)

    # Prediction section
    st.write("### Suggest Recipe Based on Ingredients")
    ingredients_input = st.text_input("Enter ingredients (comma-separated):", "tomato, cheese, bread")

    if st.button("Suggest Recipe"):
        if ingredients_input:
            ingredients_list = [ing.strip() for ing in ingredients_input.split(',')]
            ingredients_str = ' '.join(ingredients_list)
            X_pred = vectorizer.transform([ingredients_str])
            prediction = model.predict_dishes(X_pred.toarray())
            predicted_recipe = le.inverse_transform(prediction)[0]
            st.success(f"Suggested Recipe: {predicted_recipe}")
        else:
            st.error("Please enter ingredients.")

if __name__ == "__main__":
    main()
