from pathlib import Path

import pandas as pd


# ============================================================
# 0. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FILE_1 = BASE_DIR / "Online_Retail.xlsx"
FILE_2 = BASE_DIR / "online_retail_II.xlsx"

RUN_FILE_AUDIT = True


# ============================================================
# 1. FILE AUDIT
# ============================================================

def inspect_workbook(path):
    """Inspect workbook structure without cleaning, filtering, or changing data."""

    print("\n" + "=" * 80)
    print(f"WORKBOOK: {path.name}")
    print("=" * 80)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    workbook = pd.ExcelFile(path)

    print("\nSHEETS")
    print("-" * 80)

    for sheet_name in workbook.sheet_names:
        print(sheet_name)

    print("\n" + "=" * 80)
    print("SHEET AUDIT")
    print("=" * 80)

    for sheet_name in workbook.sheet_names:
        dataframe = pd.read_excel(
            path,
            sheet_name=sheet_name,
        )

        print("\n" + "-" * 80)
        print(f"SHEET: {sheet_name}")
        print("-" * 80)

        print("\nSHAPE")
        print(dataframe.shape)

        print("\nCOLUMNS")
        for number, column in enumerate(
            dataframe.columns,
            start=1,
        ):
            print(f"{number:>3}. {column}")

        print("\nDATA TYPES")
        print(dataframe.dtypes.to_string())

        print("\nMISSING VALUES")
        missing = dataframe.isna().sum()

        missing_report = pd.DataFrame(
            {
                "column": missing.index,
                "missing_count": missing.values,
                "missing_pct": (
                    missing.values
                    / len(dataframe)
                    * 100
                    if len(dataframe) > 0
                    else 0
                ),
            }
        )

        print(
            missing_report.to_string(
                index=False,
                formatters={
                    "missing_pct": lambda value: f"{value:.2f}%",
                },
            )
        )

        print("\nEXACT DUPLICATE ROWS")
        print(dataframe.duplicated().sum())

        print("\nUNIQUE VALUES PER COLUMN")
        unique_report = dataframe.nunique(
            dropna=False
        ).sort_values(
            ascending=False
        )

        print(unique_report.to_string())

        print("\nFIRST 5 ROWS")
        print(
            dataframe.head().to_string(
                index=False
            )
        )

        print("\nLAST 5 ROWS")
        print(
            dataframe.tail().to_string(
                index=False
            )
        )


# ============================================================
# 2. RUN AUDIT
# ============================================================

def run_file_audit():
    """Run the same structural inspection on both source workbooks."""

    inspect_workbook(FILE_1)
    inspect_workbook(FILE_2)


# ============================================================
# 3. MAIN
# ============================================================

def main():
    if RUN_FILE_AUDIT:
        run_file_audit()


if __name__ == "__main__":
    main()
