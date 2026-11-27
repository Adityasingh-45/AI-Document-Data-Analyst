
from data_analysis.data_loader import load_dataset

from data_analysis.data_summary import (
    get_data_summary,
    get_value_counts,
    convert_date_columns,
    extract_date_features
)

from data_analysis.visualization import (
    create_histogram,
    create_bar_chart,
    create_box_plot,
    create_heatmap
)

from data_analysis.report_generator import (
    save_report,
    generate_report
)
from rag.rag_chain import run_rag

def main(file_path):

    print("=" * 50)
    print(" AI DOCUMENT & DATA ANALYST ASSISTANT ")
    print("=" * 50)

    print("\nSupported File Formats:")
    print("1. PDF")
    print("2. DOCX")
    print("3. TXT")
    print("4. CSV")
    print("5. XLSX")

    if file_path.lower().endswith((".pdf", ".txt", ".docx")):

        print("Document Loaded")
        print("RAG system activated")

        run_rag(file_path)

    elif file_path.lower().endswith((".csv", ".xlsx")):

        print("Dataset Loaded")
        print("Data analysis system activated")

        run_data_analysis(file_path)

    else:
        print(
            "Your file is not supported. "
            "Please upload PDF, TXT, DOCX, CSV or XLSX."
        )


def run_data_analysis(file_path):

    try:
        print("\nDataset Loading...")

        df = load_dataset(file_path)

        if df is None:
            print("Dataset loading failed. Analysis stopped.")
            return

        print("\n**** Data Loaded Successfully ****")

        df = convert_date_columns(df)
        df = extract_date_features(df)

        print("\nDate Features:")
        print(df.head())

        get_data_summary(df)

        get_value_counts(df)

        create_histogram(df)
        create_bar_chart(df)
        create_box_plot(df)
        create_heatmap(df)

        report = generate_report(df)

        save_report(report)

        print("\n**** Analysis Completed Successfully ****")

    except Exception as e:
        print(f"\nAnalysis Error: {e}")


if __name__ == "__main__":

    file_path = input("Enter your file path: ")

    main(file_path)
