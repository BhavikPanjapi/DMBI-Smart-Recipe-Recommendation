class DecisionTreeModel:
    def __init__(self):
        self.model = None

    def train_model(self, X, y):
        from sklearn.tree import DecisionTreeClassifier
        self.model = DecisionTreeClassifier()
        self.model.fit(X, y)

    def predict_dishes(self, ingredients):
        if self.model is None:
            raise Exception("Model has not been trained yet.")
        return self.model.predict(ingredients)
