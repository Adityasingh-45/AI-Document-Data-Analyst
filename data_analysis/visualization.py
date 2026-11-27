import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def get_id_columns(df):

    id_col = []

    for col in df.columns:

        col_name = col.lower().replace(" ", "_")

        if (
            col_name == "id"
            or col_name.endswith("_id")
            or col_name in ["roll_no", "registration_no"]
        ):
            id_col.append(col)

    return id_col



def create_histogram(df):

    id_columns = get_id_columns(df)

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:

        if col in id_columns:
            continue

        plt.figure(figsize=(5, 5))

        sns.histplot(data=df, x=col, kde=True)

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")

        plt.tight_layout()
        plt.show()


def create_bar_chart(df):
    categorical_columns=df.select_dtypes(include=["object","category","bool"]).columns

    for col in categorical_columns:

        if(df[col].nunique()>20):
            continue

        plt.figure(figsize=(7,7))
        sns.countplot(x=col,data=df,order=df[col].value_counts().index)

        plt.show()


def create_box_plot(df):
    numerical_columns=df.select_dtypes(include=["number"]).columns

    for col in numerical_columns:
        plt.figure(figsize=(7,7))
        sns.boxplot(df[col])
        plt.show()

def crate_heatmap(df):
    numerical_columns=df.select_dtypes(include=["number"]).columns

    plt.figure(figsize=(7,7))
    sns.heatmap(numerical_columns.corr(numeric_only=True),annot=True)
    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.show()


def create_heatmap(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        print("Not enough numerical columns for correlation.")
        return

    correlation = numerical_df.corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.show()