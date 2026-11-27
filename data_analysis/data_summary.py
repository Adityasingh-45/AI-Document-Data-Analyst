import pandas as pd
def get_data_summary(df):

    print("**** Summary of dataset ****")
    print()
    print()

    print("Dataset Shape : ")
    print(df.shape)
    print()
    print("First 5 rows :")
    print(df.head())
    print()
    print("Dataset information ")
    df.info()
    print()
    print("Statical Summary ")
    print(df.describe(include="all"))
    print()
    print("Missing value ")
    print(df.isnull().sum())
    print()
    print("Duplicated value ")
    print(df.duplicated().sum())
    print()
    print("Unique Values ")
    print(df.nunique())


def get_value_counts(df):
    print()
    print("***  Value counts  ****")
    for col in df.columns:
        if(df[col].nunique()>20):
            continue
        print(df[col].value_counts(dropna=False))




def get_date_columns(df):

    date_columns = []

    date_col = df.select_dtypes(
        include=["datetime"]
    ).columns.to_list()

    date_columns.extend(date_col)

    for col in df.columns:

        if "date" in col.lower() or "time" in col.lower():

            if col not in date_columns:
                date_columns.append(col)

    for col in df.select_dtypes(include=["object"]).columns:

        if col not in date_columns:

            converted = pd.to_datetime(
                df[col],
                errors="coerce"
            )

            if converted.notna().mean() > 0.8:
                date_columns.append(col)

    return date_columns



def convert_date_columns(df):
    date_columns=get_date_columns(df)
    for col in date_columns:
        df[col]=pd.to_datetime(df[col],errors="coerce")
    return df


def extract_date_features(df):
    date_column=get_date_columns(df)
    for col in date_column:

        df[f"{col}_year"] = df[col].dt.year

        df[f"{col}_month"] = df[col].dt.month

        df[f"{col}_day"] = df[col].dt.day

        df[f"{col}_day_name"] = df[col].dt.day_name()
    
    return df


def generate_insights(df):
    print("*** Automatic find Insights ***")
    rows,columns=df.shape
    print("Dataset contain {rows} rows and {columns} columns ")

    missing_values=df.isnull().sum()

    if(missing_values>0):
        print("missing value contain ")
    else:
        print("missing value not contain ")

    numerical_columns=df.select_dtypes(["number"]).columns

    for col in numerical_columns:
        print("Average : ",df[col].mean)
        print("Maximum : ",max(df[col]))
        print("Min     : ",min(df[col]))
        