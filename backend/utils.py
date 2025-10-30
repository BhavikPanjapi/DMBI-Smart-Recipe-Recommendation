def calculate_popularity(recipes_df):
    return recipes_df['recipe_name'].value_counts()

def visualize_data(popularity_data):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    popularity_data.plot.pie(autopct='%1.1f%%', startangle=90)
    plt.title('Popularity of Dishes')
    plt.ylabel('')
    plt.show()

def plot_top_recipes_bar(popularity_data):
    import matplotlib.pyplot as plt

    top_10 = popularity_data.head(10)
    plt.figure(figsize=(10, 6))
    top_10.plot(kind='bar', color='skyblue')
    plt.title('Top 10 Recipes by Popularity')
    plt.xlabel('Recipe Name')
    plt.ylabel('Popularity')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return plt

def plot_cuisine_distribution(recipes_df):
    import matplotlib.pyplot as plt

    cuisine_counts = recipes_df['cuisine'].value_counts()
    plt.figure(figsize=(8, 8))
    cuisine_counts.plot.pie(autopct='%1.1f%%', startangle=90)
    plt.title('Cuisine Distribution')
    plt.ylabel('')
    return plt

def plot_common_ingredients(recipes_df, top_n=10):
    import matplotlib.pyplot as plt
    from collections import Counter

    all_ingredients = [ing for sublist in recipes_df['ingredients'] for ing in sublist]
    ingredient_counts = Counter(all_ingredients)
    top_ingredients = ingredient_counts.most_common(top_n)

    ingredients, counts = zip(*top_ingredients)
    plt.figure(figsize=(10, 6))
    plt.bar(ingredients, counts, color='lightgreen')
    plt.title(f'Top {top_n} Most Common Ingredients')
    plt.xlabel('Ingredient')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return plt
