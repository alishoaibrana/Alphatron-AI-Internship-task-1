import pandas as pd

# from config import TEST_DATA_PATH


class DataLoader:

    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path

    def load_train_data(self):

        train_df = pd.read_csv(self.train_path)

        print(f"Training dataset loaded successfully ({train_df.shape[0]} rows).")

        return train_df

    def load_test_data(self):

        test_df = pd.read_csv(self.test_path)

        print(f"Test dataset loaded successfully ({test_df.shape[0]} rows).")

        return test_df

# TRAIN_DATA_PATH = r"D:\Alpahtron Internship\task 1\dataset\RAW data\train.csv"
# TEST_DATA_PATH = r"D:\Alpahtron Internship\task 1\dataset\RAW data\test.csv"
# loader = DataLoader(train_path=TRAIN_DATA_PATH, test_path=TEST_DATA_PATH)

# train_data = loader.load_train_data()
# test_data = loader.load_test_data()

# print(train_data.head())