from SRC.config import (
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    DIRECTORIES
)

from SRC.data_loader import DataLoader
from SRC.data_understanding import DataUnderstanding
from SRC.data_cleaning import DataCleaner
from SRC.preprocessing import DataPreprocessor
from SRC.eda import DataEDA
from SRC.model_training import ModelTrainer
from SRC.evaluation import ModelEvaluator
from SRC.save_model import ModelSaver
from SRC.inference import ModelInference


def create_directories():

    for directory in DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)


def main():

    create_directories()

    loader = DataLoader(TRAIN_DATA_PATH, TEST_DATA_PATH)

    train_df = loader.load_train_data()
    test_df = loader.load_test_data()

    print("\nTRAIN DATASET")
    DataUnderstanding.generate_summary(train_df)

    print("\nUnique Age Values:")
    print(train_df["age"].unique()[:20])

    cleaner = DataCleaner(train_df)
    train_df = cleaner.clean_data()
    print("\nData cleaning completed successfully.")

    eda = DataEDA(train_df)
    eda.generate_plots()

    preprocessor = DataPreprocessor(train_df)

    X_train, X_test, y_train, y_test, transformer = preprocessor.preprocess()

    print(f"\nTraining Samples: {X_train.shape[0]}")
    print(f"Testing Samples: {X_test.shape[0]}")

    trainer = ModelTrainer(X_train, y_train)

    trained_models = trainer.train_models()

    evaluator = ModelEvaluator(
    trained_models,
    X_test,
    y_test
)

    results_df, best_model_name = evaluator.evaluate_models()

    best_model = trained_models[best_model_name]

    print(f"\nBest Model: {best_model_name}")

    best_model = trained_models[best_model_name]

    saver = ModelSaver(best_model)

    model_path = saver.save_model()

    inference = ModelInference(
    model_path,
    transformer
    )

    inference.predict(test_df)


if __name__ == "__main__":
    main()