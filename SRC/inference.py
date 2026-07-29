import joblib
import pandas as pd

from SRC.config import OUTPUTS_DIR


class ModelInference:

    def __init__(self, model_path, preprocessor):
        self.model = joblib.load(model_path)
        self.preprocessor = preprocessor

    def predict(self, test_df):

        if "id" in test_df.columns:
            ids = test_df["id"]
            test_df = test_df.drop(columns="id")
        else:
            ids = None

        if "age" in test_df.columns:
            test_df["age"] = pd.to_numeric(
                test_df["age"],
                errors="coerce"
            )
            test_df["age"] = test_df["age"].fillna(
                test_df["age"].median()
            )

        if "bmi" in test_df.columns:
            test_df["bmi"] = test_df["bmi"].fillna(
                test_df["bmi"].median()
            )

        processed_data = self.preprocessor.transform(test_df)

        predictions = self.model.predict(processed_data)

        output = pd.DataFrame({
            "Prediction": predictions
        })

        if ids is not None:
            output.insert(0, "id", ids)

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

        output_path = OUTPUTS_DIR / "predictions.csv"

        output.to_csv(output_path, index=False)

        print(f"Predictions saved at: {output_path}")