import pandas as pd

def load_data(file_path='data/recipes.csv'):
    df = pd.read_csv(file_path)
    df.dropna(inplace=True)  # Remove any rows with missing values
    df['ingredients'] = df['ingredients'].apply(lambda x: x.split(';'))  # Convert ingredients from string to list
    return df
