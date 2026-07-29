import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from SRC.config import FIGURES_DIR


class DataEDA:

    def __init__(self, dataframe):
        self.dataframe = dataframe.copy()

        # Convert age to numeric if required
        self.dataframe["age"] = pd.to_numeric(
            self.dataframe["age"],
            errors="coerce"
        )

    def generate_plots(self):

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        sns.set_style("whitegrid")

        # -----------------------------
        # Stroke Distribution
        # -----------------------------
        plt.figure(figsize=(6, 4))
        sns.countplot(data=self.dataframe, x="stroke")
        plt.title("Stroke Distribution")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "stroke_distribution.png")
        plt.close()

        # -----------------------------
        # Age Distribution
        # -----------------------------
        plt.figure(figsize=(6, 4))
        sns.histplot(self.dataframe["age"], bins=20)
        plt.title("Age Distribution")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "age_distribution.png")
        plt.close()

        # -----------------------------
        # BMI Distribution
        # -----------------------------
        plt.figure(figsize=(6, 4))
        sns.histplot(self.dataframe["bmi"], bins=20)
        plt.title("BMI Distribution")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "bmi_distribution.png")
        plt.close()

        # -----------------------------
        # Average Glucose Distribution
        # -----------------------------
        plt.figure(figsize=(6, 4))
        sns.histplot(self.dataframe["avg_glucose_level"], bins=20)
        plt.title("Average Glucose Level")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "glucose_distribution.png")
        plt.close()

        # -----------------------------
        # Correlation Heatmap
        # -----------------------------
        numeric_df = self.dataframe.select_dtypes(include=["number"])

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "correlation_heatmap.png")
        plt.close()

        print("EDA completed successfully.")