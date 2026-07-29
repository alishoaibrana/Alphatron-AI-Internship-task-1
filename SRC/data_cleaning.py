import pandas as pd


class DataCleaner:

    def __init__(self, dataframe):
        self.dataframe = dataframe.copy()

    def remove_id_column(self):

        if "id" in self.dataframe.columns:
            self.dataframe.drop(columns="id", inplace=True)
            print("ID column removed.")

    def remove_duplicates(self):

        duplicate_count = self.dataframe.duplicated().sum()

        if duplicate_count > 0:
            self.dataframe.drop_duplicates(inplace=True)

        print(f"Duplicate records removed: {duplicate_count}")

    def handle_missing_values(self):

        self.dataframe["age"] = pd.to_numeric(
            self.dataframe["age"],
            errors="coerce"
        )
    
        self.dataframe["age"] = self.dataframe["age"].fillna(
            self.dataframe["age"].median()
        )

        self.dataframe["bmi"] = self.dataframe["bmi"].fillna(
            self.dataframe["bmi"].median()
        )

        print("Missing values handled.")

    def validate_dataset(self):

        print("\nRemaining Missing Values")
        print(self.dataframe.isnull().sum())

    def clean_data(self):

        self.remove_id_column()
        self.remove_duplicates()
        self.handle_missing_values()
        self.validate_dataset()

        return self.dataframe