print ("its running")

class DataUnderstanding:
    @staticmethod
    def generate_summary(dataframe):
        print("\nDataset Shape")
        print(dataframe.shape)
        print("\nFirst Five Rows")
        print(dataframe.head())
        print("\nDataset Information")
        dataframe.info()
        print("\nMissing Values")
        print(dataframe.isnull().sum())
        print("\nDuplicate Records")
        print(dataframe.duplicated().sum())
        print("\nStatistical Summary")
        print(dataframe.describe(include="all"))

