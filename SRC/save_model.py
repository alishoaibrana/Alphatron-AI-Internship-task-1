import joblib

from SRC.config import MODELS_DIR


class ModelSaver:

    def __init__(self, model):
        self.model = model

    def save_model(self):

        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        model_path = MODELS_DIR / "best_model.pkl"

        joblib.dump(self.model, model_path)

        print(f"Model saved successfully at: {model_path}")

        return model_path