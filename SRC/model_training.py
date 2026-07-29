from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


class ModelTrainer:

    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def train_models(self):

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        }

        trained_models = {}

        for name, model in models.items():

            model.fit(self.X_train, self.y_train)

            trained_models[name] = model

            print(f"{name} trained successfully.")

        return trained_models