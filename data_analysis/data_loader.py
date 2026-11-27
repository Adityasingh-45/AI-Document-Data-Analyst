
import pandas as pd
import os

def load_dataset(file_path):

    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError("File does not exist!")

        if file_path.lower().endswith(".csv"):
            df = pd.read_csv(file_path)

        elif file_path.lower().endswith(".xlsx"):
            df = pd.read_excel(file_path)

        else:
            raise ValueError("Unsupported file format!")

        if df.empty:
            raise ValueError("Dataset is empty!")

        return df

    except FileNotFoundError as e:
        print(f"File Error: {e}")

    except ValueError as e:
        print(f"Data Error: {e}")

    except Exception as e:
        print(f"Unexpected Error: {e}")

    return None

