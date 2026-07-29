from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import pandas as pd

from SRC.config import METRICS_DIR, REPORTS_DIR


class ModelEvaluator:

    def __init__(self, models, X_test, y_test):
        self.models = models
        self.X_test = X_test
        self.y_test = y_test

    def evaluate_models(self):

        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        results = []
        report_text = ""

        for name, model in self.models.items():

            predictions = model.predict(self.X_test)

            accuracy = accuracy_score(self.y_test, predictions)
            precision = precision_score(self.y_test, predictions, zero_division=0)
            recall = recall_score(self.y_test, predictions, zero_division=0)
            f1 = f1_score(self.y_test, predictions, zero_division=0)
            cm = confusion_matrix(self.y_test, predictions)

            results.append({
                "Model": name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1
            })

            print(f"\n{name}")
            print(cm)

            report_text += f"\n{name}\n"
            report_text += f"Accuracy : {accuracy:.4f}\n"
            report_text += f"Precision: {precision:.4f}\n"
            report_text += f"Recall   : {recall:.4f}\n"
            report_text += f"F1 Score : {f1:.4f}\n"
            report_text += f"Confusion Matrix:\n{cm}\n\n"

        results_df = pd.DataFrame(results)

        print("\nModel Comparison")
        print(results_df)

        results_df.to_csv(
            METRICS_DIR / "model_comparison.csv",
            index=False
        )

        best_model = results_df.sort_values(
            by="Accuracy",
            ascending=False
        ).iloc[0]["Model"]

        report_text += f"\nBest Model: {best_model}\n"

        with open(
            REPORTS_DIR / "model_report.txt",
            "w",
            encoding="utf-8"
        ) as file:
            file.write(report_text)

        print("\nMetrics and report saved successfully.")

        return results_df, best_model