
def save_report(report, file_name="analysis_report.txt"):

    try:
        with open(file_name, "w", encoding="utf-8") as file:

            file.write(report)

        print(f"\nReport saved successfully: {file_name}")

    except Exception as e:
        print(f"\nReport Saving Error: {e}")


def generate_report(df):

    report = ""

    report += "******** DATA ANALYSIS REPORT ********\n\n"

    # Dataset Shape
    report += f"Total Rows: {df.shape[0]}\n"
    report += f"Total Columns: {df.shape[1]}\n\n"

    # Missing Values
    report += "******** MISSING VALUES ********\n"

    report += df.isnull().sum().to_string()

    report += "\n\n"

    # Duplicate Values
    report += "******** DUPLICATE VALUES ********\n"

    report += f"Total Duplicates: {df.duplicated().sum()}\n\n"

    # Statistical Summary
    report += "******** STATISTICAL SUMMARY ********\n"

    report += df.describe(include="all").to_string()

    return report
