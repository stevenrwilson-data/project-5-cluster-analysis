from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


# ============================================================
# TABLE OF CONTENTS
# ============================================================
#
# 0. SWITCHES
# 1. PROJECT SETTINGS
# 2. REPORT MANAGEMENT
# 3. DATA LOADING
# 4. SHARED HELPERS
# 5. FILE AUDIT
# 6. SOURCE COMPARISON
# 7. TRANSACTION AUDIT
# 8. DATE WINDOW AUDIT
# 9. CUSTOMER STRUCTURE AUDIT
# 10. CLEANING DECISION AUDIT
# 11. CANCELLATION & PRODUCT-CODE AUDIT
# 12. CLEANING
# 13. FEATURE ENGINEERING
# 14. FEATURE DIAGNOSTICS
# 15. CLUSTER DIAGNOSTICS
# 16. FINAL CLUSTERING
# 17. CLUSTER PROFILES
# 18. MANUAL-CREDIT POLICY COMPARISON
# 19. POLICY CLUSTER SENSITIVITY
# 20. VISUALIZATIONS
# 21. EXPORTS
# 22. MAIN
#
# This project intentionally stays in one Python file.
# Source data are loaded once per run and shared across active sections.
# Routine runs use a raw Parquet cache; Excel remains the source of truth.
# Analytical results are written to one evolving human-readable report.


# ============================================================
# 0. SWITCHES
# ============================================================

RUN_FILE_AUDIT = False
RUN_SOURCE_COMPARISON = False
RUN_TRANSACTION_AUDIT = False
RUN_DATE_WINDOW_AUDIT = False
RUN_CUSTOMER_STRUCTURE_AUDIT = False
RUN_CLEANING_DECISION_AUDIT = False

RUN_CANCELLATION_PRODUCT_CODE_AUDIT = False
RUN_CLEANING = True
RUN_FEATURE_ENGINEERING = True
RUN_FEATURE_DIAGNOSTICS = True
RUN_CLUSTER_DIAGNOSTICS = True
RUN_FINAL_CLUSTERING = True
RUN_CLUSTER_PROFILES = True
RUN_MANUAL_CREDIT_POLICY_COMPARISON = True
RUN_POLICY_CLUSTER_SENSITIVITY = True
RUN_VISUALIZATIONS = True
RUN_EXPORTS = True

# Raw source cache: Excel remains the source of truth; Parquet is a speed cache.
USE_RAW_PARQUET_CACHE = True
REBUILD_RAW_PARQUET_CACHE = False


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FILE_1 = BASE_DIR / "Online_Retail.xlsx"
FILE_2 = BASE_DIR / "online_retail_II.xlsx"

FILE_1_SHEET = "Online Retail"
FILE_2_SHEET_1 = "Year 2009-2010"
FILE_2_SHEET_2 = "Year 2010-2011"

OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / "cache"
RAW_CACHE_FILE = CACHE_DIR / "raw_transactions.parquet"
REPORT_FILE = OUTPUT_DIR / "analysis_report.txt"
FEATURE_FILE = OUTPUT_DIR / "customer_features.parquet"
LEGACY_FEATURE_CSV = OUTPUT_DIR / "customer_features.csv"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESET_REPORT_ON_RUN = True

ANALYSIS_END_DATE = pd.Timestamp("2011-12-09")

# Manual-credit policy is deliberately isolated so the accounting choice
# can be changed without rewriting the cleaning pipeline.
# "all"          = subtract every C-invoice M credit from net_monetary.
# "matched_only" = subtract only M credits tied to a prior invoice total.
MANUAL_CREDIT_POLICY = "all"

# Final segment labels reviewed from the completed profiles.
K3_SEGMENT_NAMES = {
    0: "Active core",
    1: "Lapsed",
    2: "Newer accounts",
}

K5_SEGMENT_NAMES = {
    0: "Newer accounts",
    1: "Lapsed high-AOV",
    2: "Lapsed low-AOV",
    3: "Key accounts",
    4: "Steady regulars",
}

# Site palette.
SITE_BG = "#041F2C"
SITE_TEXT = "#F7A399"
SITE_HEADING = "#E0D68A"
SITE_ACCENT = "#2C5E4F"
SITE_GRID = "#244453"

# Consistent segment colors across every figure.
SEGMENT_COLORS = {
    "Active core": "#E6D36A",
    "Key accounts": "#F0E29A",
    "Steady regulars": "#C9A63A",
    "Newer accounts": "#5FC6B2",
    "Lapsed": "#F18C7E",
    "Lapsed high-AOV": "#F7A399",
    "Lapsed low-AOV": "#C96A6A",
}

K3_SEGMENT_ORDER = [
    "Active core",
    "Lapsed",
    "Newer accounts",
]

K5_SEGMENT_ORDER = [
    "Key accounts",
    "Steady regulars",
    "Newer accounts",
    "Lapsed high-AOV",
    "Lapsed low-AOV",
]

FIGURE_FONT_SIZE = 12
FIGURE_TITLE_SIZE = 15
FIGURE_LABEL_SIZE = 12
FIGURE_TICK_SIZE = 11
FIGURE_LEGEND_SIZE = 11
FIGURE_ANNOTATION_SIZE = 11


STANDARD_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


# ============================================================
# 2. REPORT MANAGEMENT
# ============================================================

REPORT_HEADER = "CLUSTER ANALYSIS — ANALYSIS REPORT\n==================================\n"


def ensure_output_dir():
    """Create output and cache directories if needed."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def reset_report():
    """Start a fresh report for the active pipeline run."""

    ensure_output_dir()
    REPORT_FILE.write_text(REPORT_HEADER + "\n", encoding="utf-8")


def format_report_section(section_name, body):
    """Wrap one report section in exact, non-overlapping markers."""

    return (
        f">>> BEGIN SECTION: {section_name}\n"
        f"{body.rstrip()}\n"
        f"<<< END SECTION: {section_name}\n"
    )


def update_report_section(section_name, body):
    """Append or replace one report section using exact full-line markers."""

    ensure_output_dir()

    begin_marker = f">>> BEGIN SECTION: {section_name}\n"
    end_marker = f"<<< END SECTION: {section_name}\n"
    new_section = format_report_section(section_name, body)

    existing = (
        REPORT_FILE.read_text(encoding="utf-8")
        if REPORT_FILE.exists()
        else REPORT_HEADER + "\n"
    )

    start = existing.find(begin_marker)
    if start >= 0:
        end_start = existing.find(end_marker, start)
        if end_start < 0:
            raise ValueError(f"Report section has an unmatched marker: {section_name}")
        end = end_start + len(end_marker)
        updated = existing[:start] + new_section + existing[end:]
    else:
        updated = existing.rstrip() + "\n\n" + new_section

    REPORT_FILE.write_text(updated.rstrip() + "\n", encoding="utf-8")


def relative_output_path(path):
    """Return a project-relative path for report text and repo-safe output."""

    return path.relative_to(BASE_DIR).as_posix()


# ============================================================
# 3. DATA LOADING
# ============================================================
# Excel remains the untouched source of truth.
#
# Routine analytical runs use a raw Parquet cache because parsing the 1M+ row
# .xlsx workbook repeatedly is expensive. The cache contains only structural
# normalization:
#   - standardized column names
#   - a _SourceSheet field preserving worksheet origin
#
# No duplicates, cancellations, prices, customers, or product codes are cleaned
# in the raw cache. Those decisions remain in the auditable cleaning pipeline.
#
# The cache is automatically rebuilt when:
#   - it does not exist,
#   - REBUILD_RAW_PARQUET_CACHE is True, or
#   - the authoritative Excel workbook is newer than the cache.
#
# Historical source-audit sections bypass the cache and read Excel directly so
# their workbook-level comparisons remain faithful to the original files.


RAW_CACHE_SOURCE_COLUMN = "_SourceSheet"


def project_data_needed():
    """Return True when any active section requires source data."""

    return any(
        [
            RUN_FILE_AUDIT,
            RUN_SOURCE_COMPARISON,
            RUN_TRANSACTION_AUDIT,
            RUN_DATE_WINDOW_AUDIT,
            RUN_CUSTOMER_STRUCTURE_AUDIT,
            RUN_CLEANING_DECISION_AUDIT,
            RUN_CANCELLATION_PRODUCT_CODE_AUDIT,
            RUN_CLEANING,
            RUN_FEATURE_ENGINEERING,
            RUN_FEATURE_DIAGNOSTICS,
            RUN_CLUSTER_DIAGNOSTICS,
            RUN_FINAL_CLUSTERING,
            RUN_CLUSTER_PROFILES,
            RUN_MANUAL_CREDIT_POLICY_COMPARISON,
            RUN_POLICY_CLUSTER_SENSITIVITY,
            RUN_VISUALIZATIONS,
            RUN_EXPORTS,
        ]
    )


def historical_excel_audit_needed():
    """Return True when a section requires original workbook-level structure."""

    return any(
        [
            RUN_FILE_AUDIT,
            RUN_SOURCE_COMPARISON,
            RUN_CLEANING_DECISION_AUDIT,
        ]
    )


def raw_cache_needs_rebuild():
    """Return True when the raw Parquet cache should be regenerated."""

    if REBUILD_RAW_PARQUET_CACHE:
        return True

    if not RAW_CACHE_FILE.exists():
        return True

    if not FILE_2.exists():
        raise FileNotFoundError(f"File not found: {FILE_2}")

    return FILE_2.stat().st_mtime > RAW_CACHE_FILE.stat().st_mtime


def build_raw_parquet_cache():
    """Read the authoritative Excel workbook once and write a raw Parquet mirror."""

    print_section("BUILDING RAW PARQUET CACHE")

    if not FILE_2.exists():
        raise FileNotFoundError(f"File not found: {FILE_2}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    workbook = pd.read_excel(
        FILE_2,
        sheet_name=[FILE_2_SHEET_1, FILE_2_SHEET_2],
    )

    year_1 = standardize_columns(
        workbook[FILE_2_SHEET_1]
    )[STANDARD_COLUMNS].copy()

    year_2 = standardize_columns(
        workbook[FILE_2_SHEET_2]
    )[STANDARD_COLUMNS].copy()

    # Excel stores these identifier columns with mixed Python types:
    # ordinary invoice/product codes may arrive as integers, while cancellation
    # invoices and variant stock codes are strings. Parquet requires one stable
    # type per column, so normalize identifiers to pandas StringDtype before
    # writing the raw cache. This changes representation, not meaning.
    identifier_columns = [
        "InvoiceNo",
        "StockCode",
    ]

    text_columns = [
        "Description",
        "Country",
    ]

    for frame in [year_1, year_2]:
        for column in identifier_columns + text_columns:
            frame[column] = frame[column].astype("string")

    year_1[RAW_CACHE_SOURCE_COLUMN] = FILE_2_SHEET_1
    year_2[RAW_CACHE_SOURCE_COLUMN] = FILE_2_SHEET_2

    raw_cache = pd.concat(
        [year_1, year_2],
        ignore_index=True,
    )

    # Write atomically so an interrupted/failed Parquet conversion cannot leave
    # a corrupt cache that looks valid merely because the file exists.
    temp_cache_file = RAW_CACHE_FILE.with_suffix(".tmp.parquet")

    if temp_cache_file.exists():
        temp_cache_file.unlink()

    raw_cache.to_parquet(
        temp_cache_file,
        index=False,
    )

    temp_cache_file.replace(
        RAW_CACHE_FILE
    )

    print(
        f"Built {relative_output_path(RAW_CACHE_FILE)} "
        f"with {len(raw_cache):,} rows."
    )
    print(
        f"{FILE_2_SHEET_1}: {len(year_1):,} rows | "
        f"{FILE_2_SHEET_2}: {len(year_2):,} rows"
    )

    return raw_cache


def split_raw_cache(raw_cache):
    """Reconstruct the two source worksheets from the combined Parquet cache."""

    required = set(
        STANDARD_COLUMNS
        + [RAW_CACHE_SOURCE_COLUMN]
    )

    missing = required.difference(
        raw_cache.columns
    )

    if missing:
        raise ValueError(
            "Raw Parquet cache is missing required columns: "
            + ", ".join(sorted(missing))
        )

    year_1 = (
        raw_cache.loc[
            raw_cache[RAW_CACHE_SOURCE_COLUMN].eq(
                FILE_2_SHEET_1
            ),
            STANDARD_COLUMNS,
        ]
        .copy()
    )

    year_2 = (
        raw_cache.loc[
            raw_cache[RAW_CACHE_SOURCE_COLUMN].eq(
                FILE_2_SHEET_2
            ),
            STANDARD_COLUMNS,
        ]
        .copy()
    )

    return year_1, year_2


def load_from_raw_parquet_cache():
    """Load the raw transaction cache and reconstruct worksheet DataFrames."""

    if raw_cache_needs_rebuild():
        raw_cache = build_raw_parquet_cache()
        cache_status = "rebuilt from Excel"
    else:
        print_section("LOADING PROJECT DATA")

        try:
            raw_cache = pd.read_parquet(
                RAW_CACHE_FILE
            )
            cache_status = "loaded from Parquet cache"
        except Exception:
            # A previous interrupted run may have left an invalid cache.
            # Rebuild from the authoritative Excel source automatically.
            raw_cache = build_raw_parquet_cache()
            cache_status = "invalid cache replaced from Excel"

    year_1, year_2 = split_raw_cache(
        raw_cache
    )

    print(
        f"Source mode: {cache_status}"
    )
    print(
        f"Cache: {relative_output_path(RAW_CACHE_FILE)}"
    )
    print(
        f"{FILE_2_SHEET_1}: {len(year_1):,} rows"
    )
    print(
        f"{FILE_2_SHEET_2}: {len(year_2):,} rows"
    )

    return {
        "year_1": year_1,
        "year_2": year_2,
    }


def load_from_excel():
    """Load source workbooks directly for historical workbook-level audits."""

    print_section("LOADING PROJECT DATA")

    if not FILE_2.exists():
        raise FileNotFoundError(f"File not found: {FILE_2}")

    workbook_2 = pd.read_excel(
        FILE_2,
        sheet_name=[FILE_2_SHEET_1, FILE_2_SHEET_2],
    )

    year_1 = workbook_2[
        FILE_2_SHEET_1
    ]

    year_2 = workbook_2[
        FILE_2_SHEET_2
    ]

    data = {
        "year_1": year_1,
        "year_2": year_2,
    }

    print(
        f"{FILE_2.name} / {FILE_2_SHEET_1}: "
        f"{len(year_1):,} rows"
    )
    print(
        f"{FILE_2.name} / {FILE_2_SHEET_2}: "
        f"{len(year_2):,} rows"
    )

    if historical_excel_audit_needed():
        if not FILE_1.exists():
            raise FileNotFoundError(
                f"File not found: {FILE_1}"
            )

        data["file_1"] = pd.read_excel(
            FILE_1,
            sheet_name=FILE_1_SHEET,
        )

        print(
            f"{FILE_1.name} / {FILE_1_SHEET}: "
            f"{len(data['file_1']):,} rows"
        )

    return data


def load_project_data():
    """Load source data through Parquet cache or original Excel as appropriate."""

    if historical_excel_audit_needed():
        return load_from_excel()

    if USE_RAW_PARQUET_CACHE:
        return load_from_raw_parquet_cache()

    return load_from_excel()


def configure_plot_style():
    """Apply the project-site visual language to matplotlib output."""

    try:
        font_manager.findfont(
            "Montserrat",
            fallback_to_default=False,
        )
        font_family = "Montserrat"
    except ValueError:
        font_family = "sans-serif"

    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": FIGURE_FONT_SIZE,
            "axes.titlesize": FIGURE_TITLE_SIZE,
            "axes.labelsize": FIGURE_LABEL_SIZE,
            "xtick.labelsize": FIGURE_TICK_SIZE,
            "ytick.labelsize": FIGURE_TICK_SIZE,
            "legend.fontsize": FIGURE_LEGEND_SIZE,
            "figure.facecolor": SITE_BG,
            "axes.facecolor": SITE_BG,
            "savefig.facecolor": SITE_BG,
            "axes.edgecolor": SITE_ACCENT,
            "axes.labelcolor": SITE_TEXT,
            "axes.titlecolor": SITE_HEADING,
            "xtick.color": SITE_TEXT,
            "ytick.color": SITE_TEXT,
            "text.color": SITE_TEXT,
            "grid.color": SITE_GRID,
            "grid.alpha": 0.35,
            "legend.facecolor": SITE_BG,
            "legend.edgecolor": SITE_ACCENT,
            "legend.labelcolor": SITE_TEXT,
        }
    )


def style_axis(axis, grid_axis="y"):
    """Apply consistent axis styling after plot construction."""

    axis.tick_params(
        colors=SITE_TEXT
    )

    for spine in axis.spines.values():
        spine.set_color(
            SITE_ACCENT
        )

    axis.grid(
        True,
        axis=grid_axis,
        linewidth=0.6,
        alpha=0.25,
    )

    return axis


# ============================================================
# 4. SHARED HELPERS
# ============================================================

def print_section(title):
    """Print a consistent terminal heading."""

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def standardize_columns(dataframe):
    """Standardize only the known schema differences between source workbooks."""

    rename_map = {
        "Invoice": "InvoiceNo",
        "Price": "UnitPrice",
        "Customer ID": "CustomerID",
    }
    return dataframe.rename(columns=rename_map).copy()


def build_row_hash_counts(dataframe):
    """Create order-independent row fingerprints while preserving duplicate counts."""

    row_hash = pd.util.hash_pandas_object(dataframe, index=False)

    return (
        row_hash.value_counts()
        .rename_axis("row_hash")
        .reset_index(name="row_count")
        .sort_values("row_hash")
        .reset_index(drop=True)
    )


# ============================================================
# 5. FILE AUDIT
# ============================================================

def inspect_loaded_sheet(dataframe, workbook_name, sheet_name):
    """Inspect one already-loaded worksheet without rereading Excel."""

    print("\n" + "-" * 80)
    print(f"WORKBOOK: {workbook_name} | SHEET: {sheet_name}")
    print("-" * 80)

    print("\nSHAPE")
    print(dataframe.shape)

    print("\nCOLUMNS")
    for number, column in enumerate(dataframe.columns, start=1):
        print(f"{number:>3}. {column}")

    print("\nDATA TYPES")
    print(dataframe.dtypes.to_string())

    missing = dataframe.isna().sum()
    missing_pct = missing.div(len(dataframe)).mul(100) if len(dataframe) else 0.0

    missing_report = pd.DataFrame(
        {
            "column": missing.index,
            "missing_count": missing.values,
            "missing_pct": missing_pct.values,
        }
    )

    print("\nMISSING VALUES")
    print(
        missing_report.to_string(
            index=False,
            formatters={"missing_pct": lambda value: f"{value:.2f}%"},
        )
    )

    print("\nEXACT DUPLICATE ROWS")
    print(dataframe.duplicated().sum())

    print("\nUNIQUE VALUES PER COLUMN")
    print(dataframe.nunique(dropna=False).sort_values(ascending=False).to_string())

    print("\nFIRST 5 ROWS")
    print(dataframe.head().to_string(index=False))

    print("\nLAST 5 ROWS")
    print(dataframe.tail().to_string(index=False))


def run_file_audit(data):
    """Run the original structural inspection using shared in-memory data."""

    print_section("FILE AUDIT")

    inspect_loaded_sheet(data["file_1"], FILE_1.name, FILE_1_SHEET)
    inspect_loaded_sheet(data["year_1"], FILE_2.name, FILE_2_SHEET_1)
    inspect_loaded_sheet(data["year_2"], FILE_2.name, FILE_2_SHEET_2)


# ============================================================
# 6. SOURCE COMPARISON
# ============================================================

def compare_overlapping_sources(file_1_data, file_2_data):
    """Compare the standalone workbook with the overlapping 2010-2011 sheet."""

    left = standardize_columns(file_1_data)[STANDARD_COLUMNS]
    right = standardize_columns(file_2_data)[STANDARD_COLUMNS]

    left_hash = build_row_hash_counts(left)
    right_hash = build_row_hash_counts(right)

    comparison = left_hash.merge(
        right_hash,
        on="row_hash",
        how="outer",
        suffixes=("_file_1", "_file_2"),
    ).fillna(0)

    comparison[["row_count_file_1", "row_count_file_2"]] = comparison[
        ["row_count_file_1", "row_count_file_2"]
    ].astype("int64")

    comparison["count_difference"] = (
        comparison["row_count_file_1"] - comparison["row_count_file_2"]
    )

    mismatches = comparison.loc[comparison["count_difference"] != 0].copy()

    summary = pd.DataFrame(
        [
            {"metric": "rows_file_1", "value": len(left)},
            {"metric": "rows_file_2_overlap_sheet", "value": len(right)},
            {"metric": "unique_row_hashes_file_1", "value": len(left_hash)},
            {"metric": "unique_row_hashes_file_2", "value": len(right_hash)},
            {"metric": "mismatched_row_hashes", "value": len(mismatches)},
            {
                "metric": "rows_only_or_extra_in_file_1",
                "value": int(
                    mismatches.loc[
                        mismatches["count_difference"] > 0,
                        "count_difference",
                    ].sum()
                ),
            },
            {
                "metric": "rows_only_or_extra_in_file_2",
                "value": int(
                    -mismatches.loc[
                        mismatches["count_difference"] < 0,
                        "count_difference",
                    ].sum()
                ),
            },
        ]
    )

    return summary, mismatches


def identify_extra_overlap_rows(file_1_data, file_2_data):
    """Return the actual rows behind the source mismatch."""

    left = standardize_columns(file_1_data)[STANDARD_COLUMNS].copy()
    right = standardize_columns(file_2_data)[STANDARD_COLUMNS].copy()

    left["_row_hash"] = pd.util.hash_pandas_object(left, index=False)
    right["_row_hash"] = pd.util.hash_pandas_object(right, index=False)

    counts = pd.concat(
        [
            left["_row_hash"].value_counts().rename("count_file_1"),
            right["_row_hash"].value_counts().rename("count_file_2"),
        ],
        axis=1,
    ).fillna(0)

    counts = counts.astype("int64")
    counts["difference"] = counts["count_file_1"] - counts["count_file_2"]

    left_hashes = counts.index[counts["difference"] > 0]
    right_hashes = counts.index[counts["difference"] < 0]

    left_only = left[left["_row_hash"].isin(left_hashes)].copy()
    right_only = right[right["_row_hash"].isin(right_hashes)].copy()

    left_only["source_status"] = "only_or_extra_in_file_1"
    right_only["source_status"] = "only_or_extra_in_file_2"

    return pd.concat([left_only, right_only], ignore_index=True).drop(
        columns="_row_hash"
    )


def run_source_comparison(data):
    """Run the overlap comparison and update the persistent report."""

    print_section("SOURCE COMPARISON")

    summary, _ = compare_overlapping_sources(data["file_1"], data["year_2"])
    extra_rows = identify_extra_overlap_rows(data["file_1"], data["year_2"])

    exact_rows = (
        extra_rows.to_string(index=False)
        if len(extra_rows)
        else "No differing rows found."
    )

    body = (
        "SUMMARY\n"
        + "-" * 80
        + "\n"
        + summary.to_string(index=False)
        + "\n\nEXACT DIFFERING ROWS\n"
        + "-" * 80
        + "\n"
        + exact_rows
    )

    print(body)
    update_report_section("SOURCE COMPARISON", body)


# ============================================================
# 7. TRANSACTION AUDIT
# ============================================================

def audit_transaction_quality(dataframe, source_label):
    """Count conditions that may require later cleaning decisions."""

    data = standardize_columns(dataframe)
    invoice_text = data["InvoiceNo"].astype("string")

    report = pd.DataFrame(
        [
            ("rows", len(data)),
            ("exact_duplicate_rows", int(data.duplicated().sum())),
            ("missing_customer_id", int(data["CustomerID"].isna().sum())),
            ("missing_description", int(data["Description"].isna().sum())),
            (
                "invoice_starts_with_C",
                int(invoice_text.str.startswith("C", na=False).sum()),
            ),
            ("negative_quantity", int(data["Quantity"].lt(0).sum())),
            ("zero_quantity", int(data["Quantity"].eq(0).sum())),
            ("negative_unit_price", int(data["UnitPrice"].lt(0).sum())),
            ("zero_unit_price", int(data["UnitPrice"].eq(0).sum())),
        ],
        columns=["check", "count"],
    )

    report.insert(0, "source", source_label)
    report["pct_of_rows"] = report["count"].div(len(data)).mul(100)

    return report


def run_transaction_audit(data):
    """Run transaction-quality checks using shared in-memory data."""

    print_section("TRANSACTION AUDIT")

    report = pd.concat(
        [
            audit_transaction_quality(data["year_1"], "Year 2009-2010"),
            audit_transaction_quality(data["year_2"], "Year 2010-2011"),
        ],
        ignore_index=True,
    )

    body = report.to_string(
        index=False,
        formatters={"pct_of_rows": lambda value: f"{value:.4f}%"},
    )

    print(body)
    update_report_section("TRANSACTION AUDIT", body)


# ============================================================
# 8. DATE WINDOW AUDIT
# ============================================================

def audit_date_window(dataframe, source_label):
    """Describe observed date coverage without filtering transactions."""

    data = standardize_columns(dataframe)
    dates = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    valid_dates = dates.dropna()

    monthly = (
        pd.DataFrame({"InvoiceDate": valid_dates})
        .assign(month=lambda frame: frame["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)
        .agg(
            rows=("InvoiceDate", "size"),
            distinct_days=("InvoiceDate", lambda series: series.dt.date.nunique()),
            first_timestamp=("InvoiceDate", "min"),
            last_timestamp=("InvoiceDate", "max"),
        )
    )

    monthly.insert(0, "source", source_label)

    summary = pd.DataFrame(
        [
            ("first_timestamp", valid_dates.min() if len(valid_dates) else pd.NaT),
            ("last_timestamp", valid_dates.max() if len(valid_dates) else pd.NaT),
            (
                "distinct_calendar_days",
                valid_dates.dt.date.nunique() if len(valid_dates) else 0,
            ),
            (
                "distinct_months",
                valid_dates.dt.to_period("M").nunique() if len(valid_dates) else 0,
            ),
            ("missing_invoice_dates", int(dates.isna().sum())),
        ],
        columns=["metric", "value"],
    )

    summary.insert(0, "source", source_label)

    return summary, monthly


def run_date_window_audit(data):
    """Run date-window checks using shared in-memory data."""

    print_section("DATE WINDOW AUDIT")

    results = [
        audit_date_window(data["year_1"], "Year 2009-2010"),
        audit_date_window(data["year_2"], "Year 2010-2011"),
    ]

    summary_all = pd.concat([result[0] for result in results], ignore_index=True)
    monthly_all = pd.concat([result[1] for result in results], ignore_index=True)

    body = (
        "DATE WINDOW SUMMARY\n"
        + "-" * 80
        + "\n"
        + summary_all.to_string(index=False)
        + "\n\nMONTHLY COVERAGE\n"
        + "-" * 80
        + "\n"
        + monthly_all.to_string(index=False)
    )

    print(body)
    update_report_section("DATE WINDOW AUDIT", body)


# ============================================================
# 9. CUSTOMER STRUCTURE AUDIT
# ============================================================

def audit_customer_order_structure(dataframe, source_label):
    """Describe customer, invoice, product, and country structure."""

    data = standardize_columns(dataframe)
    customer_rows = data[data["CustomerID"].notna()]

    summary = pd.DataFrame(
        [
            ("rows", len(data)),
            ("distinct_invoices", data["InvoiceNo"].nunique(dropna=True)),
            ("distinct_customers", data["CustomerID"].nunique(dropna=True)),
            ("distinct_products", data["StockCode"].nunique(dropna=True)),
            ("distinct_countries", data["Country"].nunique(dropna=True)),
            ("rows_with_customer_id", len(customer_rows)),
        ],
        columns=["metric", "value"],
    )

    summary.insert(0, "source", source_label)
    return summary


def audit_cross_year_customers(year_1, year_2):
    """Measure customer-ID overlap between the two source sheets."""

    first = standardize_columns(year_1)
    second = standardize_columns(year_2)

    customers_1 = set(first["CustomerID"].dropna().astype("int64"))
    customers_2 = set(second["CustomerID"].dropna().astype("int64"))
    overlap = customers_1 & customers_2

    return pd.DataFrame(
        [
            ("customers_2009_2010", len(customers_1)),
            ("customers_2010_2011", len(customers_2)),
            ("customers_in_both_years", len(overlap)),
            ("customers_only_2009_2010", len(customers_1 - customers_2)),
            ("customers_only_2010_2011", len(customers_2 - customers_1)),
        ],
        columns=["metric", "value"],
    )


def run_customer_structure_audit(data):
    """Run customer/order structure checks using shared in-memory data."""

    print_section("CUSTOMER STRUCTURE AUDIT")

    summary_all = pd.concat(
        [
            audit_customer_order_structure(data["year_1"], "Year 2009-2010"),
            audit_customer_order_structure(data["year_2"], "Year 2010-2011"),
        ],
        ignore_index=True,
    )

    cross_year = audit_cross_year_customers(data["year_1"], data["year_2"])

    body = (
        "CUSTOMER / ORDER STRUCTURE\n"
        + "-" * 80
        + "\n"
        + summary_all.to_string(index=False)
        + "\n\nCROSS-YEAR CUSTOMER OVERLAP\n"
        + "-" * 80
        + "\n"
        + cross_year.to_string(index=False)
    )

    print(body)
    update_report_section("CUSTOMER STRUCTURE AUDIT", body)


# ============================================================
# 10. CLEANING DECISION AUDIT
# ============================================================

def audit_returns_and_cancellations(dataframe, source_label):
    """Measure how cancellation invoices and negative quantities overlap."""

    data = standardize_columns(dataframe)
    is_c = data["InvoiceNo"].astype("string").str.startswith("C", na=False)
    negative = data["Quantity"] < 0
    positive = data["Quantity"] > 0

    return pd.DataFrame(
        [
            ("c_invoice_and_negative_quantity", int((is_c & negative).sum())),
            ("c_invoice_and_positive_quantity", int((is_c & positive).sum())),
            ("non_c_invoice_and_negative_quantity", int((~is_c & negative).sum())),
            ("non_c_invoice_and_positive_quantity", int((~is_c & positive).sum())),
        ],
        columns=["condition", "rows"],
    ).assign(source=source_label)[["source", "condition", "rows"]]


def audit_price_anomalies(dataframe, source_label):
    """Summarize zero- and negative-price records before cleaning decisions."""

    data = standardize_columns(dataframe)
    price_condition = pd.Series("positive", index=data.index)
    price_condition.loc[data["UnitPrice"].eq(0)] = "zero"
    price_condition.loc[data["UnitPrice"].lt(0)] = "negative"

    anomalies = data.loc[price_condition.ne("positive")].copy()
    anomalies["price_condition"] = price_condition.loc[anomalies.index]
    anomalies.insert(0, "source", source_label)

    summary = (
        anomalies.groupby(["source", "price_condition"], as_index=False)
        .agg(
            rows=("InvoiceNo", "size"),
            distinct_invoices=("InvoiceNo", "nunique"),
            distinct_customers=("CustomerID", "nunique"),
            distinct_stock_codes=("StockCode", "nunique"),
            missing_customer_ids=("CustomerID", lambda s: int(s.isna().sum())),
        )
    )

    descriptions = (
        anomalies.assign(Description=anomalies["Description"].fillna("<MISSING>"))
        .groupby(["source", "price_condition", "Description"], as_index=False)
        .agg(rows=("InvoiceNo", "size"))
        .sort_values(
            ["source", "price_condition", "rows"],
            ascending=[True, True, False],
        )
        .reset_index(drop=True)
    )

    return summary, descriptions


def audit_duplicate_effects(dataframe, source_label):
    """Quantify the effect of removing exact duplicate rows."""

    data = standardize_columns(dataframe)
    duplicate_mask = data.duplicated(keep="first")
    duplicate_rows = data.loc[duplicate_mask]
    deduplicated = data.loc[~duplicate_mask]

    comparison = pd.DataFrame(
        [
            (
                "rows",
                len(data),
                len(deduplicated),
            ),
            (
                "distinct_invoices",
                data["InvoiceNo"].nunique(dropna=True),
                deduplicated["InvoiceNo"].nunique(dropna=True),
            ),
            (
                "distinct_customers",
                data["CustomerID"].nunique(dropna=True),
                deduplicated["CustomerID"].nunique(dropna=True),
            ),
            (
                "quantity_sum",
                data["Quantity"].sum(),
                deduplicated["Quantity"].sum(),
            ),
        ],
        columns=["metric", "before", "after_exact_duplicate_removal"],
    )

    comparison.insert(0, "source", source_label)
    comparison["difference"] = (
        comparison["after_exact_duplicate_removal"] - comparison["before"]
    )

    duplicate_groups = (
        duplicate_rows.groupby("InvoiceNo", as_index=False)
        .agg(
            duplicate_rows=("StockCode", "size"),
            distinct_stock_codes=("StockCode", "nunique"),
            distinct_customers=("CustomerID", "nunique"),
        )
        .sort_values("duplicate_rows", ascending=False)
        .reset_index(drop=True)
    )

    duplicate_groups.insert(0, "source", source_label)

    return comparison, duplicate_groups


def top_n_per_source(dataframe, n):
    """Return the top N rows within each source group for report display."""

    return (
        dataframe.groupby("source", group_keys=False)
        .head(n)
        .reset_index(drop=True)
    )


def run_cleaning_decision_audit(data):
    """Run evidence checks required before defining cleaning rules."""

    print_section("CLEANING DECISION AUDIT")

    extra_rows = identify_extra_overlap_rows(data["file_1"], data["year_2"])

    returns_summary = pd.concat(
        [
            audit_returns_and_cancellations(data["year_1"], "Year 2009-2010"),
            audit_returns_and_cancellations(data["year_2"], "Year 2010-2011"),
        ],
        ignore_index=True,
    )

    price_1, descriptions_1 = audit_price_anomalies(
        data["year_1"],
        "Year 2009-2010",
    )
    price_2, descriptions_2 = audit_price_anomalies(
        data["year_2"],
        "Year 2010-2011",
    )

    price_summary = pd.concat([price_1, price_2], ignore_index=True)
    descriptions = pd.concat([descriptions_1, descriptions_2], ignore_index=True)

    duplicate_1, groups_1 = audit_duplicate_effects(
        data["year_1"],
        "Year 2009-2010",
    )
    duplicate_2, groups_2 = audit_duplicate_effects(
        data["year_2"],
        "Year 2010-2011",
    )

    duplicate_summary = pd.concat([duplicate_1, duplicate_2], ignore_index=True)
    duplicate_groups = pd.concat([groups_1, groups_2], ignore_index=True)

    top_descriptions = top_n_per_source(descriptions, 20)
    top_duplicate_groups = top_n_per_source(duplicate_groups, 15)

    exact_rows = (
        extra_rows.to_string(index=False)
        if len(extra_rows)
        else "No differing rows found."
    )

    body = (
        "EXACT OVERLAP DIFFERENCE\n"
        + "-" * 80
        + "\n"
        + exact_rows
        + "\n\nRETURNS / CANCELLATION OVERLAP\n"
        + "-" * 80
        + "\n"
        + returns_summary.to_string(index=False)
        + "\n\nZERO / NEGATIVE PRICE SUMMARY\n"
        + "-" * 80
        + "\n"
        + price_summary.to_string(index=False)
        + "\n\nTOP ZERO / NEGATIVE PRICE DESCRIPTIONS BY SOURCE\n"
        + "-" * 80
        + "\n"
        + top_descriptions.to_string(index=False)
        + "\n\nEXACT DUPLICATE EFFECT\n"
        + "-" * 80
        + "\n"
        + duplicate_summary.to_string(index=False)
        + "\n\nLARGEST DUPLICATE INVOICE GROUPS BY SOURCE\n"
        + "-" * 80
        + "\n"
        + top_duplicate_groups.to_string(index=False)
    )

    print(body)
    update_report_section("CLEANING DECISION AUDIT", body)


# ============================================================
# 11. CANCELLATION & PRODUCT-CODE AUDIT
# ============================================================
# Build the actual working transaction table before cleaning:
# concatenate both sheets, quantify the overlap, remove exact duplicates,
# then audit cancellations, non-product codes, missing-ID revenue, and
# extreme cancellation cases. This section still does not apply final
# cleaning rules.


NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "C2",
    "S",
    "BANK CHARGES",
    "AMAZONFEE",
    "ADJUST",
}


def build_combined_working_table(data):
    """Concatenate both yearly sheets and remove exact duplicate rows."""

    year_1 = standardize_columns(data["year_1"])
    year_2 = standardize_columns(data["year_2"])

    combined = pd.concat([year_1, year_2], ignore_index=True)
    duplicate_mask = combined.duplicated(keep="first")
    deduplicated = combined.loc[~duplicate_mask].copy()

    overlap_window = combined[
        combined["InvoiceDate"].between(
            pd.Timestamp("2010-12-01 00:00:00"),
            pd.Timestamp("2010-12-09 23:59:59"),
        )
    ].copy()

    overlap_summary = pd.DataFrame(
        [
            ("rows_sheet_1", len(year_1)),
            ("rows_sheet_2", len(year_2)),
            ("rows_after_concat", len(combined)),
            ("exact_duplicates_after_concat", int(duplicate_mask.sum())),
            ("rows_after_exact_dedup", len(deduplicated)),
            ("rows_in_overlap_window_before_dedup", len(overlap_window)),
            (
                "exact_duplicates_in_overlap_window",
                int(overlap_window.duplicated(keep="first").sum()),
            ),
        ],
        columns=["metric", "value"],
    )

    return deduplicated, overlap_summary


def audit_missing_customer_revenue(dataframe):
    """Quantify gross line value attached to rows with missing CustomerID."""

    data = dataframe.copy()
    data["LineValue"] = data["Quantity"] * data["UnitPrice"]

    total_value = data["LineValue"].sum()
    missing = data[data["CustomerID"].isna()]
    missing_value = missing["LineValue"].sum()

    return pd.DataFrame(
        [
            ("all_rows", len(data), total_value),
            ("missing_customer_id", len(missing), missing_value),
            (
                "identified_customer_id",
                int(data["CustomerID"].notna().sum()),
                data.loc[data["CustomerID"].notna(), "LineValue"].sum(),
            ),
        ],
        columns=["group", "rows", "gross_line_value"],
    ).assign(
        pct_rows=lambda frame: frame["rows"].div(len(data)).mul(100),
        pct_gross_value=lambda frame: frame["gross_line_value"].div(total_value).mul(100),
    )


def audit_non_product_codes(dataframe):
    """Summarize known and pattern-based operational/non-product stock codes."""

    data = dataframe.copy()
    stock = data["StockCode"].astype("string").str.upper()

    pattern_mask = (
        stock.isin(NON_PRODUCT_CODES)
        | stock.str.startswith("GIFT_", na=False)
        | stock.str.startswith("DCGS", na=False)
    )

    flagged = data.loc[pattern_mask].copy()
    flagged["LineValue"] = flagged["Quantity"] * flagged["UnitPrice"]

    if flagged.empty:
        return pd.DataFrame(
            columns=[
                "StockCode",
                "rows",
                "invoices",
                "customers",
                "quantity_sum",
                "line_value_sum",
                "example_description",
            ]
        )

    return (
        flagged.groupby("StockCode", as_index=False)
        .agg(
            rows=("InvoiceNo", "size"),
            invoices=("InvoiceNo", "nunique"),
            customers=("CustomerID", "nunique"),
            quantity_sum=("Quantity", "sum"),
            line_value_sum=("LineValue", "sum"),
            example_description=("Description", "first"),
        )
        .sort_values("rows", ascending=False)
        .reset_index(drop=True)
    )


def audit_negative_quantity_customer_ids(dataframe):
    """Check whether non-C negative quantities survive when CustomerID is present."""

    data = dataframe.copy()
    is_c = data["InvoiceNo"].astype("string").str.startswith("C", na=False)
    non_c_negative = data[(~is_c) & data["Quantity"].lt(0)]

    return pd.DataFrame(
        [
            ("non_c_negative_rows", len(non_c_negative)),
            (
                "non_c_negative_with_customer_id",
                int(non_c_negative["CustomerID"].notna().sum()),
            ),
            (
                "non_c_negative_missing_customer_id",
                int(non_c_negative["CustomerID"].isna().sum()),
            ),
            (
                "non_c_negative_distinct_customers",
                non_c_negative["CustomerID"].nunique(dropna=True),
            ),
        ],
        columns=["metric", "value"],
    )


def match_cancellations(dataframe):
    """Match C-invoice rows to prior purchases by customer, stock code, and unit price.

    Matching is quantity-aware: each cancellation consumes available positive
    quantity from the most recent eligible earlier purchase rows for the same
    customer/product/price. The audit reports matched and unmatched units rather
    than assuming every negative row has a valid original purchase.
    """

    data = dataframe.copy()
    data = data[data["CustomerID"].notna()].copy()
    data["InvoiceText"] = data["InvoiceNo"].astype("string")
    data["is_c_invoice"] = data["InvoiceText"].str.startswith("C", na=False)

    purchases = data[
        (~data["is_c_invoice"])
        & data["Quantity"].gt(0)
        & data["UnitPrice"].gt(0)
    ].copy()

    cancellations = data[
        data["is_c_invoice"]
        & data["Quantity"].lt(0)
        & data["UnitPrice"].gt(0)
    ].copy()

    purchases = purchases.sort_values("InvoiceDate").copy()
    cancellations = cancellations.sort_values("InvoiceDate").copy()

    pools = {}

    for row in purchases.itertuples(index=False):
        key = (row.CustomerID, row.StockCode, row.UnitPrice)
        pools.setdefault(key, []).append(
            {
                "invoice": row.InvoiceNo,
                "date": row.InvoiceDate,
                "remaining_qty": float(row.Quantity),
            }
        )

    results = []

    for row in cancellations.itertuples(index=False):
        key = (row.CustomerID, row.StockCode, row.UnitPrice)
        cancel_qty = float(abs(row.Quantity))
        remaining = cancel_qty
        matched_qty = 0.0

        candidates = pools.get(key, [])

        for purchase in reversed(candidates):
            if purchase["date"] > row.InvoiceDate or purchase["remaining_qty"] <= 0:
                continue

            take = min(remaining, purchase["remaining_qty"])
            purchase["remaining_qty"] -= take
            remaining -= take
            matched_qty += take

            if remaining <= 0:
                break

        results.append(
            {
                "CancellationInvoice": row.InvoiceNo,
                "CustomerID": row.CustomerID,
                "StockCode": row.StockCode,
                "UnitPrice": row.UnitPrice,
                "CancellationDate": row.InvoiceDate,
                "cancelled_qty": cancel_qty,
                "matched_qty": matched_qty,
                "unmatched_qty": remaining,
                "matched_value": matched_qty * row.UnitPrice,
                "unmatched_value": remaining * row.UnitPrice,
            }
        )

    detail = pd.DataFrame(results)

    if detail.empty:
        summary = pd.DataFrame(
            [
                ("cancellation_rows", 0),
                ("cancelled_units", 0.0),
                ("matched_units", 0.0),
                ("unmatched_units", 0.0),
                ("matched_value", 0.0),
                ("unmatched_value", 0.0),
            ],
            columns=["metric", "value"],
        )
    else:
        summary = pd.DataFrame(
            [
                ("cancellation_rows", len(detail)),
                ("cancelled_units", detail["cancelled_qty"].sum()),
                ("matched_units", detail["matched_qty"].sum()),
                ("unmatched_units", detail["unmatched_qty"].sum()),
                ("matched_value", detail["matched_value"].sum()),
                ("unmatched_value", detail["unmatched_value"].sum()),
            ],
            columns=["metric", "value"],
        )

    return summary, detail


def audit_extreme_cancellation_accounts(dataframe, customer_ids):
    """Show signed transaction totals for known extreme cancellation cases."""

    data = dataframe[dataframe["CustomerID"].isin(customer_ids)].copy()
    data["LineValue"] = data["Quantity"] * data["UnitPrice"]
    data["is_c_invoice"] = (
        data["InvoiceNo"].astype("string").str.startswith("C", na=False)
    )

    summary = (
        data.groupby("CustomerID", as_index=False)
        .agg(
            rows=("InvoiceNo", "size"),
            invoices=("InvoiceNo", "nunique"),
            signed_quantity=("Quantity", "sum"),
            signed_value=("LineValue", "sum"),
            cancellation_rows=("is_c_invoice", "sum"),
        )
    )

    detail = data[
        [
            "CustomerID",
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "LineValue",
            "is_c_invoice",
        ]
    ].sort_values(["CustomerID", "InvoiceDate"])

    return summary, detail


def run_cancellation_product_code_audit(data):
    """Build the combined working table and run the next cleaning-evidence batch."""

    print_section("CANCELLATION & PRODUCT-CODE AUDIT")

    combined, overlap_summary = build_combined_working_table(data)

    missing_customer = audit_missing_customer_revenue(combined)
    non_product = audit_non_product_codes(combined)
    non_c_negative = audit_negative_quantity_customer_ids(combined)
    cancellation_summary, cancellation_detail = match_cancellations(combined)
    extreme_summary, extreme_detail = audit_extreme_cancellation_accounts(
        combined,
        customer_ids=[12346, 16446],
    )

    top_unmatched = (
        cancellation_detail.sort_values("unmatched_value", ascending=False)
        .head(25)
        if not cancellation_detail.empty
        else cancellation_detail
    )

    body = (
        "COMBINED DATA / OVERLAP CHECK\n"
        + "-" * 80
        + "\n"
        + overlap_summary.to_string(index=False)
        + "\n\nMISSING CUSTOMER ID — ROWS AND GROSS LINE VALUE\n"
        + "-" * 80
        + "\n"
        + missing_customer.to_string(
            index=False,
            formatters={
                "gross_line_value": lambda value: f"{value:,.2f}",
                "pct_rows": lambda value: f"{value:.2f}%",
                "pct_gross_value": lambda value: f"{value:.2f}%",
            },
        )
        + "\n\nNON-C NEGATIVE QUANTITY / CUSTOMER-ID CHECK\n"
        + "-" * 80
        + "\n"
        + non_c_negative.to_string(index=False)
        + "\n\nKNOWN / PATTERN-BASED NON-PRODUCT STOCK CODES\n"
        + "-" * 80
        + "\n"
        + non_product.to_string(
            index=False,
            formatters={"line_value_sum": lambda value: f"{value:,.2f}"},
        )
        + "\n\nCANCELLATION MATCHING SUMMARY\n"
        + "-" * 80
        + "\n"
        + cancellation_summary.to_string(
            index=False,
            formatters={"value": lambda value: f"{value:,.2f}"},
        )
        + "\n\nTOP UNMATCHED CANCELLATION ROWS\n"
        + "-" * 80
        + "\n"
        + (
            top_unmatched.to_string(index=False)
            if not top_unmatched.empty
            else "No cancellation rows found."
        )
        + "\n\nEXTREME CANCELLATION ACCOUNT SUMMARY\n"
        + "-" * 80
        + "\n"
        + extreme_summary.to_string(
            index=False,
            formatters={"signed_value": lambda value: f"{value:,.2f}"},
        )
        + "\n\nEXTREME CANCELLATION ACCOUNT DETAIL\n"
        + "-" * 80
        + "\n"
        + extreme_detail.to_string(
            index=False,
            formatters={"LineValue": lambda value: f"{value:,.2f}"},
        )
    )

    print(body)
    update_report_section("CANCELLATION & PRODUCT-CODE AUDIT", body)


# ============================================================
# 12. CLEANING
# ============================================================
# Pipeline order:
#   dedupe -> identified customers -> valid price -> remove A invoices
#   -> classify stock codes -> remove same-day full cancellation errors
#   -> match remaining product cancellations -> identify manual refunds
#
# Product cancellation matching uses CustomerID + StockCode + transaction order.
# Price is intentionally not a key because refund prices can differ from the
# original purchase price.

EXCLUDED_CODES = {
    "POST",
    "DOT",
    "C2",
    "D",
    "S",
    "BANK CHARGES",
    "ADJUST",
    "AMAZONFEE",
    "PADS",
    "CRUK",
    "B",
}


def normalize_stock_code(series):
    """Normalize stock codes for classification without changing source values."""

    return series.astype("string").str.strip().str.upper()


def classify_stock_codes(stock_codes):
    """Classify merchandise, manual credits, excluded codes, and unknown codes."""

    code = normalize_stock_code(stock_codes)
    result = pd.Series("unclassified", index=stock_codes.index, dtype="string")

    # Ordinary merchandise is normally five digits with an optional letter suffix.
    merchandise_mask = code.str.fullmatch(r"\d{5}[A-Z]{0,2}", na=False)
    result.loc[merchandise_mask] = "merchandise"
    result.loc[code.eq("SP1002")] = "merchandise"

    result.loc[code.eq("M")] = "manual"
    result.loc[code.isin(EXCLUDED_CODES)] = "excluded"
    result.loc[code.str.startswith("ADJUST", na=False)] = "excluded"
    result.loc[code.str.startswith("TEST", na=False)] = "excluded"
    result.loc[code.str.startswith("GIFT_", na=False)] = "excluded"
    result.loc[code.str.startswith("DCGS", na=False)] = "excluded"

    return result


def build_cleaning_base(data):
    """Concatenate both source sheets and remove exact duplicates."""

    year_1 = standardize_columns(data["year_1"])
    year_2 = standardize_columns(data["year_2"])
    combined = pd.concat([year_1, year_2], ignore_index=True)
    deduplicated = combined.drop_duplicates().copy()
    return combined, deduplicated


def cleaning_step(label, dataframe, previous_rows=None):
    """Create one row in the cleaning audit trail."""

    positive = dataframe["Quantity"].gt(0) & dataframe["UnitPrice"].gt(0)
    positive_value = (
        dataframe.loc[positive, "Quantity"] * dataframe.loc[positive, "UnitPrice"]
    ).sum()

    return {
        "step": label,
        "rows": len(dataframe),
        "rows_removed": 0 if previous_rows is None else previous_rows - len(dataframe),
        "customers": dataframe["CustomerID"].nunique(dropna=True),
        "invoices": dataframe["InvoiceNo"].nunique(dropna=True),
        "positive_gross_value": positive_value,
    }


def audit_special_stock_codes(dataframe):
    """Show only manual, excluded, or unclassified stock codes after core filters."""

    data = dataframe.copy()
    data["StockCodeText"] = data["StockCode"].astype("string").str.strip()
    data["CodeClass"] = classify_stock_codes(data["StockCode"])
    special = data[data["CodeClass"].isin(["manual", "excluded", "unclassified"])]

    if special.empty:
        return pd.DataFrame(
            columns=[
                "StockCodeText",
                "CodeClass",
                "rows",
                "customers",
                "invoices",
                "quantity_sum",
                "example_description",
            ]
        )

    return (
        special.groupby(["StockCodeText", "CodeClass"], as_index=False)
        .agg(
            rows=("InvoiceNo", "size"),
            customers=("CustomerID", "nunique"),
            invoices=("InvoiceNo", "nunique"),
            quantity_sum=("Quantity", "sum"),
            example_description=("Description", "first"),
        )
        .sort_values(["CodeClass", "rows", "StockCodeText"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def identify_same_day_full_cancellations(purchases, cancellations):
    """Remove customer/product/day groups whose purchase and cancel quantities net to zero."""

    purchase = purchases.copy()
    cancel = cancellations.copy()
    purchase["day"] = purchase["InvoiceDate"].dt.normalize()
    cancel["day"] = cancel["InvoiceDate"].dt.normalize()
    cancel["cancel_qty"] = cancel["Quantity"].abs()

    purchase_groups = (
        purchase.groupby(["CustomerID", "StockCode", "day"], as_index=False)
        .agg(
            purchase_qty=("Quantity", "sum"),
            purchase_value=("LineValue", "sum"),
            purchase_invoices=("InvoiceNo", "nunique"),
        )
    )
    cancel_groups = (
        cancel.groupby(["CustomerID", "StockCode", "day"], as_index=False)
        .agg(
            cancel_qty=("cancel_qty", "sum"),
            cancel_value=("ReturnValue", "sum"),
            cancellation_invoices=("InvoiceNo", "nunique"),
        )
    )

    pairs = purchase_groups.merge(
        cancel_groups,
        on=["CustomerID", "StockCode", "day"],
        how="inner",
    )
    pairs = pairs[pairs["purchase_qty"].eq(pairs["cancel_qty"])].copy()
    error_keys = set(zip(pairs["CustomerID"], pairs["StockCode"], pairs["day"]))

    purchase_keys = list(zip(purchase["CustomerID"], purchase["StockCode"], purchase["day"]))
    cancel_keys = list(zip(cancel["CustomerID"], cancel["StockCode"], cancel["day"]))

    purchase_error_mask = pd.Series([key in error_keys for key in purchase_keys], index=purchase.index)
    cancel_error_mask = pd.Series([key in error_keys for key in cancel_keys], index=cancel.index)

    return purchase.loc[~purchase_error_mask].copy(), cancel.loc[~cancel_error_mask].copy(), pairs


def match_product_cancellations(purchases, cancellations):
    """Match remaining product cancellations to earlier purchases by account and product."""

    purchases = purchases.sort_values("InvoiceDate").copy()
    cancellations = cancellations.sort_values("InvoiceDate").copy()
    remaining_qty = purchases["Quantity"].astype(float).to_dict()
    pools = {}

    for row in purchases.itertuples():
        pools.setdefault((row.CustomerID, row.StockCode), []).append(row.Index)

    records = []
    for row in cancellations.itertuples():
        key = (row.CustomerID, row.StockCode)
        remaining_cancel = float(abs(row.Quantity))
        matched_qty = 0.0
        prior_candidates = [
            idx
            for idx in pools.get(key, [])
            if purchases.at[idx, "InvoiceDate"] <= row.InvoiceDate
        ]

        for purchase_index in reversed(prior_candidates):
            if remaining_cancel <= 0:
                break
            available = remaining_qty[purchase_index]
            if available <= 0:
                continue
            matched = min(remaining_cancel, available)
            remaining_qty[purchase_index] -= matched
            remaining_cancel -= matched
            matched_qty += matched

        records.append(
            {
                "CancellationInvoice": row.InvoiceNo,
                "CustomerID": row.CustomerID,
                "StockCode": row.StockCode,
                "CancellationDate": row.InvoiceDate,
                "cancelled_qty": float(abs(row.Quantity)),
                "matched_qty": matched_qty,
                "unmatched_qty": remaining_cancel,
                "cancelled_value": float(abs(row.Quantity) * row.UnitPrice),
                "no_prior_observed_purchase": len(prior_candidates) == 0,
            }
        )

    return pd.DataFrame(records)


def identify_manual_refunds(purchases, manual_credits):
    """Match individual M-credit lines to prior merchandise invoice totals.

    An M credit is accepted as a customer-level refund only when its value
    matches an earlier merchandise invoice total within one penny. Unresolved
    M credits remain visible in the audit instead of being forced into spend.
    """

    invoice_totals = (
        purchases.groupby(["CustomerID", "InvoiceNo", "InvoiceDate"], as_index=False)
        .agg(invoice_value=("LineValue", "sum"))
        .sort_values("InvoiceDate")
    )
    invoice_totals["used"] = False

    records = []
    for row in manual_credits.sort_values("InvoiceDate").itertuples():
        credit_value = float(abs(row.Quantity * row.UnitPrice))
        candidates = invoice_totals[
            invoice_totals["CustomerID"].eq(row.CustomerID)
            & invoice_totals["InvoiceDate"].le(row.InvoiceDate)
            & ~invoice_totals["used"]
            & invoice_totals["invoice_value"].sub(credit_value).abs().le(0.01)
        ]

        if candidates.empty:
            matched_invoice = pd.NA
            matched_value = 0.0
        else:
            idx = candidates.index[-1]
            matched_invoice = invoice_totals.at[idx, "InvoiceNo"]
            matched_value = credit_value
            invoice_totals.at[idx, "used"] = True

        records.append(
            {
                "CancellationInvoice": row.InvoiceNo,
                "CustomerID": row.CustomerID,
                "CancellationDate": row.InvoiceDate,
                "manual_credit_value": credit_value,
                "matched_purchase_invoice": matched_invoice,
                "matched_refund_value": matched_value,
                "unresolved_manual_credit_value": credit_value - matched_value,
            }
        )

    return pd.DataFrame(records)


def reconcile_manual_credits(purchases, manual_matches):
    """Reconcile all M credits between purchase customers and credit-only customers."""

    if manual_matches.empty:
        return pd.DataFrame(
            [
                ("all_manual_credit_value", 0.0),
                ("manual_credit_value_purchase_customers", 0.0),
                ("manual_credit_value_credit_only_customers", 0.0),
                ("matched_refund_value", 0.0),
                ("unresolved_credit_value_purchase_customers", 0.0),
                ("unresolved_credit_value_credit_only_customers", 0.0),
            ],
            columns=["metric", "value"],
        )

    purchase_customers = set(purchases["CustomerID"].dropna().unique())
    manual = manual_matches.copy()
    manual["has_observed_purchase"] = manual["CustomerID"].isin(purchase_customers)

    return pd.DataFrame(
        [
            ("all_manual_credit_value", manual["manual_credit_value"].sum()),
            (
                "manual_credit_value_purchase_customers",
                manual.loc[manual["has_observed_purchase"], "manual_credit_value"].sum(),
            ),
            (
                "manual_credit_value_credit_only_customers",
                manual.loc[~manual["has_observed_purchase"], "manual_credit_value"].sum(),
            ),
            ("matched_refund_value", manual["matched_refund_value"].sum()),
            (
                "unresolved_credit_value_purchase_customers",
                manual.loc[
                    manual["has_observed_purchase"],
                    "unresolved_manual_credit_value",
                ].sum(),
            ),
            (
                "unresolved_credit_value_credit_only_customers",
                manual.loc[
                    ~manual["has_observed_purchase"],
                    "unresolved_manual_credit_value",
                ].sum(),
            ),
        ],
        columns=["metric", "value"],
    )


def run_cleaning(data):
    """Build cleaned components for customer-level feature engineering."""

    print_section("CLEANING")

    combined, working = build_cleaning_base(data)
    audit_rows = [cleaning_step("raw concatenated sheets", combined)]

    previous_rows = len(combined)
    audit_rows.append(cleaning_step("after exact deduplication", working, previous_rows))

    missing_customer_audit = audit_missing_customer_revenue(
        working
    )

    previous_rows = len(working)
    working = working[working["CustomerID"].notna()].copy()
    audit_rows.append(cleaning_step("after dropping missing CustomerID", working, previous_rows))

    previous_rows = len(working)
    working = working[working["UnitPrice"].gt(0)].copy()
    audit_rows.append(cleaning_step("after removing UnitPrice <= 0", working, previous_rows))

    previous_rows = len(working)
    working = working[~working["InvoiceNo"].astype("string").str.startswith("A", na=False)].copy()
    audit_rows.append(cleaning_step("after removing A invoices", working, previous_rows))

    special_codes = audit_special_stock_codes(working)
    working["CodeClass"] = classify_stock_codes(working["StockCode"])
    working["LineValue"] = working["Quantity"] * working["UnitPrice"]

    invoice_text = working["InvoiceNo"].astype("string")
    is_c = invoice_text.str.startswith("C", na=False)

    purchases = working[
        working["CodeClass"].eq("merchandise") & ~is_c & working["Quantity"].gt(0)
    ].copy()
    purchases["LineValue"] = purchases["Quantity"] * purchases["UnitPrice"]

    product_cancellations = working[
        working["CodeClass"].eq("merchandise") & is_c & working["Quantity"].lt(0)
    ].copy()
    product_cancellations["ReturnValue"] = (
        product_cancellations["Quantity"].abs() * product_cancellations["UnitPrice"]
    )

    manual_credits = working[
        working["CodeClass"].eq("manual") & is_c & working["Quantity"].lt(0)
    ].copy()

    purchases, product_cancellations, same_day_errors = identify_same_day_full_cancellations(
        purchases,
        product_cancellations,
    )

    product_matches = match_product_cancellations(purchases, product_cancellations)
    manual_matches = identify_manual_refunds(purchases, manual_credits)
    manual_reconciliation = reconcile_manual_credits(purchases, manual_matches)

    cleaning_audit = pd.DataFrame(audit_rows)
    product_summary = pd.DataFrame(
        [
            ("same_day_full_cancel_pairs_removed", len(same_day_errors)),
            ("same_day_purchase_value_removed", same_day_errors["purchase_value"].sum()),
            ("remaining_product_cancellation_rows", len(product_matches)),
            ("remaining_cancelled_units", product_matches["cancelled_qty"].sum()),
            ("matched_units", product_matches["matched_qty"].sum()),
            ("unmatched_units", product_matches["unmatched_qty"].sum()),
            ("remaining_cancelled_value", product_matches["cancelled_value"].sum()),
            (
                "unmatched_units_no_prior_observed_purchase",
                product_matches.loc[
                    product_matches["no_prior_observed_purchase"], "unmatched_qty"
                ].sum(),
            ),
        ],
        columns=["metric", "value"],
    )

    top_unmatched = (
        product_matches[product_matches["unmatched_qty"].gt(0)]
        .sort_values("cancelled_value", ascending=False)
        .head(20)
    )

    body = (
        "CLEANING AUDIT TRAIL\n"
        + "-" * 80
        + "\n"
        + cleaning_audit.to_string(
            index=False,
            formatters={"positive_gross_value": lambda value: f"{value:,.2f}"},
        )
        + "\n\nSPECIAL STOCK CODES AFTER CORE FILTERS\n"
        + "-" * 80
        + "\n"
        + (special_codes.to_string(index=False) if not special_codes.empty else "No manual, excluded, or unclassified codes survived.")
        + "\n\nPRODUCT CANCELLATION SUMMARY AFTER SAME-DAY ERROR REMOVAL\n"
        + "-" * 80
        + "\n"
        + product_summary.to_string(index=False)
        + "\n\nMANUAL CREDIT RECONCILIATION\n"
        + "-" * 80
        + "\n"
        + manual_reconciliation.to_string(
            index=False,
            formatters={"value": lambda value: f"{value:,.2f}"},
        )
        + "\n\nTOP UNMATCHED PRODUCT CANCELLATIONS\n"
        + "-" * 80
        + "\n"
        + (top_unmatched.to_string(index=False) if not top_unmatched.empty else "None")
    )

    print(body)
    update_report_section("CLEANING", body)

    return {
        "purchases": purchases,
        "product_cancellations": product_cancellations,
        "product_matches": product_matches,
        "manual_credits": manual_credits,
        "manual_matches": manual_matches,
        "manual_reconciliation": manual_reconciliation,
        "same_day_errors": same_day_errors,
        "special_codes": special_codes,
        "cleaning_audit": cleaning_audit,
        "product_summary": product_summary,
        "missing_customer_audit": missing_customer_audit,
    }


# ============================================================
# 13. FEATURE ENGINEERING
# ============================================================
# Full observation window: December 2009 through December 9, 2011.
# Recency and tenure are anchored to 2011-12-09.
#
# Clustering features are intentionally limited to four distinct behavioral
# dimensions. Spend, product variety, returns, country, and one-time status are
# retained for profiling rather than allowed to dominate Euclidean distance.


def primary_country(series):
    """Return the most frequent non-missing country for one customer."""

    values = series.dropna()
    return values.mode().iloc[0] if not values.empty else pd.NA


def build_customer_features_for_policy(cleaned, policy):
    """Build customer features under one manual-credit accounting policy."""

    if policy not in {"all", "matched_only"}:
        raise ValueError(
            "policy must be 'all' or 'matched_only'."
        )

    purchases = cleaned["purchases"].copy()
    product_cancellations = cleaned["product_cancellations"].copy()
    manual_credits = cleaned["manual_credits"].copy()
    manual_matches = cleaned["manual_matches"].copy()

    purchases["PurchaseDate"] = (
        purchases["InvoiceDate"].dt.normalize()
    )

    purchases["GrossLineValue"] = (
        purchases["Quantity"]
        * purchases["UnitPrice"]
    )

    base = (
        purchases.groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            first_purchase=("PurchaseDate", "min"),
            last_purchase=("PurchaseDate", "max"),
            frequency=("InvoiceNo", "nunique"),
            gross_monetary=("GrossLineValue", "sum"),
            distinct_products=("StockCode", "nunique"),
            primary_country=("Country", primary_country),
        )
    )

    product_returns = (
        product_cancellations.groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            product_return_value=("ReturnValue", "sum"),
            product_return_rows=("InvoiceNo", "size"),
        )
    )

    all_manual_credits = (
        manual_credits.assign(
            ManualCreditValue=(
                manual_credits["Quantity"].abs()
                * manual_credits["UnitPrice"]
            )
        )
        .groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            manual_credit_value=("ManualCreditValue", "sum"),
            manual_credit_rows=("InvoiceNo", "size"),
        )
    )

    if manual_matches.empty:
        matched_manual_returns = pd.DataFrame(
            columns=[
                "CustomerID",
                "matched_manual_refund_value",
            ]
        )
    else:
        matched_manual_returns = (
            manual_matches.groupby(
                "CustomerID",
                as_index=False,
            )
            .agg(
                matched_manual_refund_value=(
                    "matched_refund_value",
                    "sum",
                )
            )
        )

    features = (
        base.merge(
            product_returns,
            on="CustomerID",
            how="left",
        )
        .merge(
            all_manual_credits,
            on="CustomerID",
            how="left",
        )
        .merge(
            matched_manual_returns,
            on="CustomerID",
            how="left",
        )
    )

    fill_columns = [
        "product_return_value",
        "product_return_rows",
        "manual_credit_value",
        "manual_credit_rows",
        "matched_manual_refund_value",
    ]

    features[fill_columns] = (
        features[fill_columns].fillna(0.0)
    )

    features["return_value"] = (
        features["product_return_value"]
        + features["matched_manual_refund_value"]
    )

    if policy == "all":
        monetary_manual_credit = (
            features["manual_credit_value"]
        )
    else:
        monetary_manual_credit = (
            features["matched_manual_refund_value"]
        )

    features[
        "manual_credit_applied_to_monetary"
    ] = monetary_manual_credit

    features["net_monetary"] = (
        features["gross_monetary"]
        - features["product_return_value"]
        - features[
            "manual_credit_applied_to_monetary"
        ]
    ).round(2)

    features["avg_order_value"] = (
        features["net_monetary"]
        / features["frequency"]
    ).round(2)

    features["return_rate"] = (
        features["return_value"]
        / features["gross_monetary"]
    ).fillna(0.0)

    features["recency_days"] = (
        ANALYSIS_END_DATE
        - features["last_purchase"]
    ).dt.days

    features["tenure_days"] = (
        ANALYSIS_END_DATE
        - features["first_purchase"]
    ).dt.days

    before_positive_filter = len(features)

    features = (
        features[
            features["net_monetary"].gt(0)
        ]
        .copy()
    )

    removed_nonpositive = (
        before_positive_filter
        - len(features)
    )

    features["one_time_account"] = (
        features["frequency"].eq(1)
    )

    ordered_columns = [
        "CustomerID",
        "recency_days",
        "tenure_days",
        "frequency",
        "net_monetary",
        "avg_order_value",
        "distinct_products",
        "return_rate",
        "primary_country",
        "first_purchase",
        "last_purchase",
        "gross_monetary",
        "return_value",
        "product_return_value",
        "manual_credit_value",
        "matched_manual_refund_value",
        "manual_credit_applied_to_monetary",
        "one_time_account",
    ]

    features = (
        features[ordered_columns]
        .sort_values("CustomerID")
        .reset_index(drop=True)
    )

    return features, removed_nonpositive


def run_feature_engineering(cleaned):
    """Build and persist the corrected customer-account feature table."""

    print_section("FEATURE ENGINEERING")

    features, removed_nonpositive = (
        build_customer_features_for_policy(
            cleaned,
            MANUAL_CREDIT_POLICY,
        )
    )

    ensure_output_dir()

    if LEGACY_FEATURE_CSV.exists():
        LEGACY_FEATURE_CSV.unlink()

    features.to_parquet(
        FEATURE_FILE,
        index=False,
    )

    profile_columns = [
        "recency_days",
        "tenure_days",
        "frequency",
        "net_monetary",
        "avg_order_value",
        "distinct_products",
        "return_rate",
    ]

    validation = pd.DataFrame(
        [
            (
                "customer_count",
                len(features),
            ),
            (
                "duplicate_customer_ids",
                int(
                    features[
                        "CustomerID"
                    ]
                    .duplicated()
                    .sum()
                ),
            ),
            (
                "missing_values",
                int(
                    features[
                        profile_columns
                    ]
                    .isna()
                    .sum()
                    .sum()
                ),
            ),
            (
                "customers_removed_net_monetary_le_0",
                removed_nonpositive,
            ),
            (
                "one_time_accounts",
                int(
                    features[
                        "one_time_account"
                    ].sum()
                ),
            ),
            (
                "one_time_account_pct",
                features[
                    "one_time_account"
                ].mean()
                * 100,
            ),
            (
                "analysis_end_date",
                ANALYSIS_END_DATE.date(),
            ),
            (
                "manual_credit_policy",
                MANUAL_CREDIT_POLICY,
            ),
        ],
        columns=["metric", "value"],
    )

    describe = (
        features[
            profile_columns
        ]
        .describe(
            percentiles=[
                0.25,
                0.5,
                0.75,
                0.9,
                0.95,
                0.99,
            ]
        )
        .T
    )

    skew = (
        features[
            profile_columns
        ]
        .skew()
        .rename("skew")
        .to_frame()
    )

    correlation = (
        features[
            profile_columns
        ]
        .corr(method="spearman")
    )

    validation_accounts = (
        features[
            features["CustomerID"].isin(
                [
                    12346,
                    15098,
                    16446,
                    14063,
                    15413,
                    12536,
                    16252,
                ]
            )
        ][
            [
                "CustomerID",
                "frequency",
                "gross_monetary",
                "product_return_value",
                "manual_credit_value",
                "matched_manual_refund_value",
                "manual_credit_applied_to_monetary",
                "net_monetary",
                "return_rate",
            ]
        ]
    )

    body = (
        "FEATURE TABLE VALIDATION\n"
        + "-" * 80
        + "\n"
        + validation.to_string(index=False)
        + "\n\nVALIDATION ACCOUNTS\n"
        + "-" * 80
        + "\n"
        + (
            validation_accounts.to_string(
                index=False
            )
            if not validation_accounts.empty
            else (
                "No validation accounts survived "
                "the positive-net filter."
            )
        )
        + "\n\nFEATURE DISTRIBUTIONS\n"
        + "-" * 80
        + "\n"
        + describe.to_string()
        + "\n\nFEATURE SKEW\n"
        + "-" * 80
        + "\n"
        + skew.to_string()
        + "\n\nSPEARMAN CORRELATION MATRIX\n"
        + "-" * 80
        + "\n"
        + correlation.to_string()
        + "\n\nFEATURE OUTPUT\n"
        + "-" * 80
        + f"\n{relative_output_path(FEATURE_FILE)}"
        + "\nLegacy customer_features.csv removed if present."
        + "\nRaw transaction cache: "
        + relative_output_path(RAW_CACHE_FILE)
        + "\nConfigured manual-credit policy: "
        + MANUAL_CREDIT_POLICY
    )

    print(body)

    update_report_section(
        "FEATURE ENGINEERING",
        body,
    )

    return features


# ============================================================
# 14. FEATURE DIAGNOSTICS
# ============================================================

CLUSTER_FEATURES = [
    "recency_days",
    "log_frequency",
    "log_avg_order_value",
    "tenure_days",
]


def prepare_clustering_matrix(features):
    """Create the four-feature transformed and standardized clustering matrix."""

    model = features[["recency_days", "frequency", "avg_order_value", "tenure_days"]].copy()
    model["log_frequency"] = np.log1p(model["frequency"])
    model["log_avg_order_value"] = np.log1p(model["avg_order_value"])
    model = model[CLUSTER_FEATURES]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(model)
    return model, scaled, scaler


def run_feature_diagnostics(features):
    """Document the exact clustering inputs and transformed distributions."""

    print_section("FEATURE DIAGNOSTICS")

    model, scaled, _ = prepare_clustering_matrix(features)
    scaled_frame = pd.DataFrame(scaled, columns=CLUSTER_FEATURES)

    diagnostics = pd.DataFrame(
        {
            "raw_or_transformed_skew": model.skew(),
            "scaled_mean": scaled_frame.mean(),
            "scaled_std": scaled_frame.std(ddof=0),
        }
    )

    body = (
        "CLUSTERING FEATURES\n"
        + "-" * 80
        + "\nrecency_days\nlog1p(frequency)\nlog1p(avg_order_value)\ntenure_days"
        + "\n\nTRANSFORM / SCALE CHECK\n"
        + "-" * 80
        + "\n"
        + diagnostics.to_string()
    )

    print(body)
    update_report_section("FEATURE DIAGNOSTICS", body)
    return model, scaled


# ============================================================
# 15. CLUSTER DIAGNOSTICS
# ============================================================


def seed_stability(scaled, reference_labels, k, seeds=20):
    """Mean ARI across independent k-means seeds against the reference fit."""

    scores = []
    for seed in range(seeds):
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(scaled)
        scores.append(adjusted_rand_score(reference_labels, labels))
    return float(np.mean(scores))


def bootstrap_stability(scaled, reference_labels, k, resamples=20):
    """Fit bootstrap samples and compare full-data predictions to reference labels."""

    rng = np.random.default_rng(42)
    n = len(scaled)
    scores = []

    for _ in range(resamples):
        sample_indices = rng.integers(0, n, size=n)
        model = KMeans(n_clusters=k, n_init=20, random_state=42)
        model.fit(scaled[sample_indices])
        predicted = model.predict(scaled)
        scores.append(adjusted_rand_score(reference_labels, predicted))

    return float(np.mean(scores))


def build_rfm_baseline(features):
    """Create an RFM quintile-score baseline for comparison with k-means."""

    baseline = features[["CustomerID", "recency_days", "frequency", "net_monetary"]].copy()
    baseline["r_score"] = pd.qcut(
        baseline["recency_days"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1],
    ).astype(int)
    baseline["f_score"] = pd.qcut(
        baseline["frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)
    baseline["m_score"] = pd.qcut(
        baseline["net_monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)
    baseline["rfm_score"] = baseline[["r_score", "f_score", "m_score"]].sum(axis=1)
    return baseline


def choose_candidate_k(results):
    """Recommend a diagnostic candidate without finalizing the production k."""

    ranked = results.copy()
    ranked["silhouette_rank"] = ranked["silhouette"].rank(ascending=False, method="min")
    ranked["db_rank"] = ranked["davies_bouldin"].rank(ascending=True, method="min")
    ranked["ch_rank"] = ranked["calinski_harabasz"].rank(ascending=False, method="min")
    ranked["seed_rank"] = ranked["seed_ari"].rank(ascending=False, method="min")
    ranked["bootstrap_rank"] = ranked["bootstrap_ari"].rank(ascending=False, method="min")
    ranked["rank_sum"] = ranked[
        ["silhouette_rank", "db_rank", "ch_rank", "seed_rank", "bootstrap_rank"]
    ].sum(axis=1)
    return int(ranked.sort_values(["rank_sum", "k"]).iloc[0]["k"])


def save_diagnostic_figures(results):
    """Save compact method figures styled to the project site."""

    ensure_output_dir()
    configure_plot_style()

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(10.2, 4.6),
    )

    axes[0].plot(
        results["k"],
        results["inertia"],
        marker="o",
        color=SITE_HEADING,
        linewidth=2.4,
        markersize=6,
    )
    axes[0].set_title(
        "K-means Elbow"
    )
    axes[0].set_xlabel(
        "k"
    )
    axes[0].set_ylabel(
        "Inertia"
    )
    style_axis(
        axes[0]
    )

    axes[1].plot(
        results["k"],
        results["silhouette"],
        marker="o",
        color=SITE_TEXT,
        linewidth=2.4,
        markersize=6,
    )
    axes[1].set_title(
        "Silhouette by k"
    )
    axes[1].set_xlabel(
        "k"
    )
    axes[1].set_ylabel(
        "Silhouette score"
    )
    style_axis(
        axes[1]
    )

    figure.tight_layout()

    elbow_path = (
        FIGURE_DIR
        / "cluster_diagnostics_elbow_silhouette.png"
    )

    figure.savefig(
        elbow_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    figure, axis = plt.subplots(
        figsize=(6.4, 4.6)
    )

    axis.plot(
        results["k"],
        results["seed_ari"],
        marker="o",
        label="20 seeds",
        color=SITE_HEADING,
        linewidth=2.4,
        markersize=6,
    )

    axis.plot(
        results["k"],
        results["bootstrap_ari"],
        marker="o",
        label="20 bootstraps",
        color=SITE_TEXT,
        linewidth=2.4,
        markersize=6,
    )

    axis.set_title(
        "Cluster Stability by k"
    )

    axis.set_xlabel(
        "k"
    )

    axis.set_ylabel(
        "Mean adjusted Rand index"
    )

    style_axis(
        axis
    )

    axis.legend(
        frameon=True,
    )

    figure.tight_layout()

    stability_path = (
        FIGURE_DIR
        / "cluster_diagnostics_stability.png"
    )

    figure.savefig(
        stability_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return (
        elbow_path,
        stability_path,
    )


def run_cluster_diagnostics(features):
    """Evaluate k=2..10 without finalizing the production cluster count."""

    print_section("CLUSTER DIAGNOSTICS")

    _, scaled, _ = prepare_clustering_matrix(features)
    records = []
    reference_labels_by_k = {}

    for k in range(2, 11):
        reference = KMeans(n_clusters=k, n_init=50, random_state=42)
        labels = reference.fit_predict(scaled)
        reference_labels_by_k[k] = labels

        records.append(
            {
                "k": k,
                "inertia": reference.inertia_,
                "silhouette": silhouette_score(scaled, labels),
                "davies_bouldin": davies_bouldin_score(scaled, labels),
                "calinski_harabasz": calinski_harabasz_score(scaled, labels),
                "seed_ari": seed_stability(scaled, labels, k),
                "bootstrap_ari": bootstrap_stability(scaled, labels, k),
            }
        )

    results = pd.DataFrame(records)
    candidate_k = choose_candidate_k(results)
    kmeans_labels = reference_labels_by_k[candidate_k]

    ward_labels = AgglomerativeClustering(
        n_clusters=candidate_k,
        linkage="ward",
    ).fit_predict(scaled)
    ward_ari = adjusted_rand_score(kmeans_labels, ward_labels)

    baseline = build_rfm_baseline(features)
    if candidate_k == 3:
        diagnostic_labels = pd.Series(
            kmeans_labels
        ).map(
            K3_SEGMENT_NAMES
        )
        diagnostic_labels.name = "segment"
    else:
        diagnostic_labels = pd.Series(
            kmeans_labels,
            name="cluster",
        )

    mapping = pd.crosstab(
        diagnostic_labels,
        baseline["rfm_score"].reset_index(drop=True),
    )

    elbow_path, stability_path = save_diagnostic_figures(results)

    best_silhouette_k = int(results.loc[results["silhouette"].idxmax(), "k"])
    best_stability_k = int(results.loc[results["bootstrap_ari"].idxmax(), "k"])

    recommendation = (
        f"Selected k = {candidate_k}. Silhouette alone favors k = {best_silhouette_k}; "
        f"bootstrap stability is highest at k = {best_stability_k}. The selected value "
        f"balances internal separation, stability, and business interpretability."
    )

    body = (
        "K-MEANS DIAGNOSTICS, k = 2..10\n"
        + "-" * 80
        + "\n"
        + results.to_string(index=False)
        + "\n\nWARD HIERARCHICAL AGREEMENT AT DIAGNOSTIC CANDIDATE\n"
        + "-" * 80
        + f"\nCandidate k: {candidate_k}"
        + f"\nAdjusted Rand index, Ward vs k-means: {ward_ari:.4f}"
        + "\n\nRFM QUINTILE-SCORE BASELINE CROSSTAB\n"
        + "-" * 80
        + "\n"
        + mapping.to_string()
        + "\n\nDIAGNOSTIC RECOMMENDATION\n"
        + "-" * 80
        + "\n"
        + recommendation
        + "\n\nFIGURES\n"
        + "-" * 80
        + f"\n{relative_output_path(elbow_path)}"
        + f"\n{relative_output_path(stability_path)}"
    )

    print(body)
    update_report_section("CLUSTER DIAGNOSTICS", body)
    return {
        "results": results,
        "candidate_k": candidate_k,
        "ward_ari": float(ward_ari),
        "rfm_mapping": mapping,
        "elbow_path": elbow_path,
        "stability_path": stability_path,
    }


# ============================================================
# 16. FINAL CLUSTERING
# ============================================================


def fit_cluster_solution(features, k):
    """Fit one reproducible k-means solution on the approved four-feature matrix."""

    _, scaled, scaler = prepare_clustering_matrix(features)
    model = KMeans(n_clusters=k, n_init=50, random_state=42)
    labels = model.fit_predict(scaled)

    return {
        "k": k,
        "model": model,
        "labels": labels,
        "scaled": scaled,
        "scaler": scaler,
    }


def run_final_clustering(features):
    """Fit final k=3 lifecycle stages and k=5 business-action segments."""

    print_section(
        "FINAL CLUSTERING"
    )

    result_3 = fit_cluster_solution(
        features,
        3,
    )

    result_5 = fit_cluster_solution(
        features,
        5,
    )

    clustered = features.copy()

    clustered["cluster_k3"] = (
        result_3["labels"]
    )

    clustered["cluster_k5"] = (
        result_5["labels"]
    )

    clustered["segment_k3"] = (
        clustered["cluster_k3"].map(
            K3_SEGMENT_NAMES
        )
    )

    clustered["segment_k5"] = (
        clustered["cluster_k5"].map(
            K5_SEGMENT_NAMES
        )
    )

    clustered.to_parquet(
        FEATURE_FILE,
        index=False,
    )

    sizes_3 = (
        clustered["segment_k3"]
        .value_counts()
        .reindex(
            K3_SEGMENT_ORDER
        )
        .rename("customers")
        .to_frame()
    )

    sizes_5 = (
        clustered["segment_k5"]
        .value_counts()
        .reindex(
            K5_SEGMENT_ORDER
        )
        .rename("customers")
        .to_frame()
    )

    split = pd.crosstab(
        clustered["segment_k3"],
        clustered["segment_k5"],
    ).reindex(
        index=K3_SEGMENT_ORDER,
        columns=K5_SEGMENT_ORDER,
        fill_value=0,
    )

    body = (
        "PRIMARY SOLUTION: THREE LIFECYCLE STAGES\n"
        + "-" * 80
        + "\n"
        + sizes_3.to_string()
        + "\n\nBUSINESS VIEW: FIVE ACTION SEGMENTS\n"
        + "-" * 80
        + "\n"
        + sizes_5.to_string()
        + "\n\nTHREE STAGES → FIVE ACTIONS\n"
        + "-" * 80
        + "\n"
        + split.to_string()
        + "\n\nCLUSTERED FEATURE TABLE\n"
        + "-" * 80
        + f"\n{relative_output_path(FEATURE_FILE)}"
    )

    print(
        body
    )

    update_report_section(
        "FINAL CLUSTERING",
        body,
    )

    return {
        "features": clustered,
        "k3": result_3,
        "k5": result_5,
    }


# ============================================================
# 17. CLUSTER PROFILES
# ============================================================

PROFILE_FEATURES = [
    "recency_days",
    "tenure_days",
    "frequency",
    "net_monetary",
    "avg_order_value",
    "distinct_products",
    "return_rate",
]


def build_cluster_profile(features, segment_column):
    """Create customer share, revenue share, and mean/median profile statistics."""

    total_customers = len(
        features
    )

    total_revenue = (
        features["net_monetary"].sum()
    )

    summary = (
        features.groupby(
            segment_column
        )
        .agg(
            customers=("CustomerID", "size"),
            net_revenue=("net_monetary", "sum"),
            one_time_pct=("one_time_account", "mean"),
            uk_pct=(
                "primary_country",
                lambda series: (
                    series.eq(
                        "United Kingdom"
                    ).mean()
                ),
            ),
        )
    )

    summary["customer_pct"] = (
        summary["customers"]
        / total_customers
        * 100
    )

    summary["net_revenue_pct"] = (
        summary["net_revenue"]
        / total_revenue
        * 100
    )

    summary["one_time_pct"] *= 100
    summary["uk_pct"] *= 100

    means = (
        features.groupby(
            segment_column
        )[PROFILE_FEATURES]
        .mean()
        .add_suffix("_mean")
    )

    medians = (
        features.groupby(
            segment_column
        )[PROFILE_FEATURES]
        .median()
        .add_suffix("_median")
    )

    profile = (
        summary.join(
            means
        )
        .join(
            medians
        )
    )

    front = [
        "customers",
        "customer_pct",
        "net_revenue",
        "net_revenue_pct",
        "one_time_pct",
        "uk_pct",
    ]

    remaining = [
        column
        for column in profile.columns
        if column not in front
    ]

    return profile[
        front + remaining
    ]


def save_profile_heatmap_k5(features):
    """Save k=5 standardized-median profile heatmap centered at zero."""

    configure_plot_style()

    heatmap_features = [
        "recency_days",
        "tenure_days",
        "frequency",
        "net_monetary",
        "avg_order_value",
        "distinct_products",
    ]

    scaler = StandardScaler()

    standardized = pd.DataFrame(
        scaler.fit_transform(
            features[heatmap_features]
        ),
        columns=heatmap_features,
        index=features.index,
    )

    standardized["segment_k5"] = (
        features["segment_k5"].values
    )

    ordered_segments = K5_SEGMENT_ORDER

    medians = (
        standardized.groupby(
            "segment_k5"
        )[heatmap_features]
        .median()
        .reindex(
            ordered_segments
        )
    )

    maximum = float(
        np.nanmax(
            np.abs(
                medians.to_numpy()
            )
        )
    )

    norm = TwoSlopeNorm(
        vmin=-maximum,
        vcenter=0,
        vmax=maximum,
    )

    cmap = LinearSegmentedColormap.from_list(
        "site_diverging",
        [
            "#B86464",
            SITE_BG,
            "#D6C16C",
        ],
    )

    figure, axis = plt.subplots(
        figsize=(12.6, 5.8)
    )

    image = axis.imshow(
        medians.to_numpy(),
        aspect="auto",
        cmap=cmap,
        norm=norm,
    )

    axis.set_xticks(
        range(
            len(heatmap_features)
        )
    )

    axis.set_xticklabels(
        [
            "Days since last order",
            "Tenure",
            "Orders",
            "Net value",
            "Order value",
            "Products",
        ],
        rotation=24,
        ha="right",
    )

    axis.set_yticks(
        range(
            len(medians.index)
        )
    )

    axis.set_yticklabels(
        medians.index
    )

    axis.set_title(
        "Five Action Segments — Standardized Median Profiles"
    )

    for row_index in range(
        medians.shape[0]
    ):
        for column_index in range(
            medians.shape[1]
        ):
            value = medians.iloc[
                row_index,
                column_index,
            ]

            text_color = (
                "white"
                if abs(value) >= maximum * 0.40
                else SITE_HEADING
            )

            axis.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    colorbar = figure.colorbar(
        image,
        ax=axis,
        label="Standardized median",
    )

    colorbar.ax.yaxis.label.set_color(
        SITE_TEXT
    )

    colorbar.ax.tick_params(
        colors=SITE_TEXT
    )

    figure.tight_layout(
        pad=1.6
    )

    heatmap_path = (
        FIGURE_DIR
        / "cluster_profile_heatmap_k5.png"
    )

    figure.savefig(
        heatmap_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return heatmap_path


def rfm_segment_crosstab(features, segment_column):
    """Cross-tab named segments against the RFM quintile-score baseline."""

    baseline = build_rfm_baseline(
        features
    )

    return pd.crosstab(
        features[
            segment_column
        ].reset_index(
            drop=True
        ),
        baseline[
            "rfm_score"
        ].reset_index(
            drop=True
        ),
    )


def run_cluster_profiles(clustered):
    """Profile three lifecycle stages and five business-action segments."""

    print_section(
        "CLUSTER PROFILES"
    )

    features = (
        clustered["features"].copy()
    )

    profile_3 = build_cluster_profile(
        features,
        "segment_k3",
    ).reindex(
        K3_SEGMENT_ORDER
    )

    profile_5 = build_cluster_profile(
        features,
        "segment_k5",
    ).reindex(
        K5_SEGMENT_ORDER
    )

    split = pd.crosstab(
        features["segment_k3"],
        features["segment_k5"],
    ).reindex(
        index=K3_SEGMENT_ORDER,
        columns=K5_SEGMENT_ORDER,
        fill_value=0,
    )

    rfm_3 = rfm_segment_crosstab(
        features,
        "segment_k3",
    ).reindex(
        list(
            K3_SEGMENT_NAMES.values()
        ),
        fill_value=0,
    )

    rfm_5 = rfm_segment_crosstab(
        features,
        "segment_k5",
    ).reindex(
        list(
            K5_SEGMENT_NAMES.values()
        ),
        fill_value=0,
    )

    heatmap_path = (
        save_profile_heatmap_k5(
            features
        )
    )

    profile_formatters = {
        "customer_pct": (
            lambda value: f"{value:.2f}"
        ),
        "net_revenue": (
            lambda value: f"{value:,.2f}"
        ),
        "net_revenue_pct": (
            lambda value: f"{value:.2f}"
        ),
        "one_time_pct": (
            lambda value: f"{value:.2f}"
        ),
        "uk_pct": (
            lambda value: f"{value:.2f}"
        ),
    }

    body = (
        "THREE LIFECYCLE STAGES — k=3\n"
        + "-" * 80
        + "\n"
        + profile_3.to_string(
            formatters=profile_formatters
        )
        + "\n\nFIVE BUSINESS-ACTION SEGMENTS — k=5\n"
        + "-" * 80
        + "\n"
        + profile_5.to_string(
            formatters=profile_formatters
        )
        + "\n\nTHREE STAGES → FIVE ACTIONS\n"
        + "-" * 80
        + "\n"
        + split.to_string()
        + "\n\nRFM CROSSTAB — THREE STAGES\n"
        + "-" * 80
        + "\n"
        + rfm_3.to_string()
        + "\n\nRFM CROSSTAB — FIVE ACTION SEGMENTS\n"
        + "-" * 80
        + "\n"
        + rfm_5.to_string()
        + "\n\nPROFILE FIGURE\n"
        + "-" * 80
        + f"\n{relative_output_path(heatmap_path)}"
    )

    print(
        body
    )

    update_report_section(
        "CLUSTER PROFILES",
        body,
    )

    return {
        "k3_profile": profile_3,
        "k5_profile": profile_5,
        "k3_to_k5": split,
        "rfm_k3": rfm_3,
        "rfm_k5": rfm_5,
        "heatmap_path": heatmap_path,
    }


# ============================================================
# 18. MANUAL-CREDIT POLICY COMPARISON
# ============================================================


def run_manual_credit_policy_comparison(cleaned):
    """Compare both accounting treatments without selecting a new policy."""

    purchases = cleaned["purchases"].copy()
    product_cancellations = cleaned["product_cancellations"].copy()
    manual_credits = cleaned["manual_credits"].copy()
    manual_matches = cleaned["manual_matches"].copy()

    purchases["GrossLineValue"] = (
        purchases["Quantity"]
        * purchases["UnitPrice"]
    )

    base = (
        purchases.groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            gross_monetary=("GrossLineValue", "sum"),
            frequency=("InvoiceNo", "nunique"),
        )
    )

    product_returns = (
        product_cancellations.groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            product_return_value=("ReturnValue", "sum"),
        )
    )

    manual_values = (
        manual_credits.assign(
            manual_credit_value=(
                manual_credits["Quantity"].abs()
                * manual_credits["UnitPrice"]
            )
        )
        .groupby(
            "CustomerID",
            as_index=False,
        )
        .agg(
            manual_credit_value=("manual_credit_value", "sum"),
        )
    )

    if manual_matches.empty:
        matched_values = pd.DataFrame(
            columns=[
                "CustomerID",
                "matched_manual_refund_value",
            ]
        )
    else:
        matched_values = (
            manual_matches.groupby(
                "CustomerID",
                as_index=False,
            )
            .agg(
                matched_manual_refund_value=(
                    "matched_refund_value",
                    "sum",
                )
            )
        )

    compare = (
        base.merge(
            product_returns,
            on="CustomerID",
            how="left",
        )
        .merge(
            manual_values,
            on="CustomerID",
            how="left",
        )
        .merge(
            matched_values,
            on="CustomerID",
            how="left",
        )
    )

    fill_columns = [
        "product_return_value",
        "manual_credit_value",
        "matched_manual_refund_value",
    ]

    compare[fill_columns] = (
        compare[fill_columns].fillna(0.0)
    )

    compare["net_all_manual"] = (
        compare["gross_monetary"]
        - compare["product_return_value"]
        - compare["manual_credit_value"]
    ).round(2)

    compare["net_matched_only"] = (
        compare["gross_monetary"]
        - compare["product_return_value"]
        - compare["matched_manual_refund_value"]
    ).round(2)

    compare["policy_difference"] = (
        compare["net_matched_only"]
        - compare["net_all_manual"]
    ).round(2)

    all_positive = compare["net_all_manual"].gt(0)
    matched_positive = compare["net_matched_only"].gt(0)

    affected = compare[
        compare["policy_difference"].abs().gt(0.01)
    ].copy()

    affected["difference_pct_of_matched_only"] = np.where(
        affected["net_matched_only"].abs().gt(0),
        affected["policy_difference"]
        / affected["net_matched_only"].abs()
        * 100,
        np.nan,
    )

    summary = pd.DataFrame(
        [
            (
                "configured_policy",
                MANUAL_CREDIT_POLICY,
            ),
            (
                "customers_positive_all_manual",
                int(all_positive.sum()),
            ),
            (
                "customers_positive_matched_only",
                int(matched_positive.sum()),
            ),
            (
                "customers_removed_only_under_all_manual",
                int(
                    (
                        ~all_positive
                        & matched_positive
                    ).sum()
                ),
            ),
            (
                "customers_with_policy_difference",
                len(affected),
            ),
            (
                "customers_difference_gt_10_pct",
                int(
                    affected[
                        "difference_pct_of_matched_only"
                    ]
                    .abs()
                    .gt(10)
                    .sum()
                ),
            ),
            (
                "positive_net_revenue_all_manual",
                round(
                    compare.loc[
                        all_positive,
                        "net_all_manual",
                    ].sum(),
                    2,
                ),
            ),
            (
                "positive_net_revenue_matched_only",
                round(
                    compare.loc[
                        matched_positive,
                        "net_matched_only",
                    ].sum(),
                    2,
                ),
            ),
        ],
        columns=["metric", "value"],
    )

    focus_ids = [
        12346,
        12536,
        14063,
        15098,
        15413,
        16252,
        16446,
    ]

    focus = (
        compare[
            compare["CustomerID"].isin(
                focus_ids
            )
        ][
            [
                "CustomerID",
                "gross_monetary",
                "product_return_value",
                "manual_credit_value",
                "matched_manual_refund_value",
                "net_all_manual",
                "net_matched_only",
                "policy_difference",
            ]
        ]
        .sort_values("CustomerID")
        .reset_index(drop=True)
    )

    body = (
        "MANUAL-CREDIT POLICY COMPARISON\n"
        + "-" * 80
        + "\nThis section compares both treatments without changing "
        + "the configured production policy."
        + "\n\nSUMMARY\n"
        + "-" * 80
        + "\n"
        + summary.to_string(index=False)
        + "\n\nFOCUS ACCOUNTS\n"
        + "-" * 80
        + "\n"
        + (
            focus.to_string(index=False)
            if not focus.empty
            else "No focus accounts present."
        )
        + "\n\nConfigured production policy: "
+ MANUAL_CREDIT_POLICY
+ ". Sensitivity is tested separately below."
    )

    print_section(
        "MANUAL-CREDIT POLICY COMPARISON"
    )

    print(body)

    update_report_section(
        "MANUAL-CREDIT POLICY COMPARISON",
        body,
    )

    return {
        "summary": summary,
        "focus": focus,
        "comparison": compare,
    }


# ============================================================
# 19. POLICY CLUSTER SENSITIVITY
# ============================================================


def best_label_alignment(reference_labels, comparison_labels):
    """Find the k=3 label permutation with maximum direct agreement."""

    unique_reference = sorted(
        np.unique(reference_labels)
    )

    unique_comparison = sorted(
        np.unique(comparison_labels)
    )

    if (
        len(unique_reference) != 3
        or len(unique_comparison) != 3
    ):
        raise ValueError(
            "best_label_alignment currently expects k=3."
        )

    best_mapping = None
    best_agreement = -1.0
    best_aligned = None

    for permutation in permutations(
        unique_reference
    ):
        mapping = dict(
            zip(
                unique_comparison,
                permutation,
            )
        )

        aligned = np.array(
            [
                mapping[label]
                for label in comparison_labels
            ]
        )

        agreement = np.mean(
            reference_labels == aligned
        )

        if agreement > best_agreement:
            best_agreement = agreement
            best_mapping = mapping
            best_aligned = aligned

    return (
        best_mapping,
        best_aligned,
        best_agreement,
    )


def median_policy_profile(features, cluster_column):
    """Return compact median cluster profiles for policy comparison."""

    return (
        features.groupby(
            cluster_column
        )
        .agg(
            customers=("CustomerID", "size"),
            recency_days=("recency_days", "median"),
            tenure_days=("tenure_days", "median"),
            frequency=("frequency", "median"),
            net_monetary=("net_monetary", "median"),
            avg_order_value=("avg_order_value", "median"),
        )
        .sort_index()
    )


def run_policy_cluster_sensitivity(cleaned):
    """Test whether the manual-credit rule materially changes k=3 clustering."""

    print_section(
        "POLICY CLUSTER SENSITIVITY"
    )

    features_all, removed_all = (
        build_customer_features_for_policy(
            cleaned,
            "all",
        )
    )

    features_matched, removed_matched = (
        build_customer_features_for_policy(
            cleaned,
            "matched_only",
        )
    )

    result_all = fit_cluster_solution(
        features_all,
        3,
    )

    result_matched = fit_cluster_solution(
        features_matched,
        3,
    )

    clustered_all = features_all.copy()
    clustered_all["cluster_all"] = (
        result_all["labels"]
    )

    clustered_matched = (
        features_matched.copy()
    )

    clustered_matched["cluster_matched"] = (
        result_matched["labels"]
    )

    common = (
        clustered_all[
            [
                "CustomerID",
                "cluster_all",
                "net_monetary",
            ]
        ]
        .rename(
            columns={
                "net_monetary": (
                    "net_monetary_all"
                )
            }
        )
        .merge(
            clustered_matched[
                [
                    "CustomerID",
                    "cluster_matched",
                    "net_monetary",
                ]
            ].rename(
                columns={
                    "net_monetary": (
                        "net_monetary_matched"
                    )
                }
            ),
            on="CustomerID",
            how="inner",
        )
    )

    ari = adjusted_rand_score(
        common["cluster_all"],
        common["cluster_matched"],
    )

    mapping, aligned_labels, agreement = (
        best_label_alignment(
            common[
                "cluster_all"
            ].to_numpy(),
            common[
                "cluster_matched"
            ].to_numpy(),
        )
    )

    common[
        "cluster_matched_aligned"
    ] = aligned_labels

    common[
        "same_cluster_after_alignment"
    ] = (
        common["cluster_all"]
        == common[
            "cluster_matched_aligned"
        ]
    )

    common[
        "monetary_difference"
    ] = (
        common[
            "net_monetary_matched"
        ]
        - common[
            "net_monetary_all"
        ]
    )

    all_only_ids = sorted(
        set(
            clustered_all["CustomerID"]
        )
        - set(
            clustered_matched["CustomerID"]
        )
    )

    matched_only_ids = sorted(
        set(
            clustered_matched["CustomerID"]
        )
        - set(
            clustered_all["CustomerID"]
        )
    )

    sizes_all = (
        clustered_all[
            "cluster_all"
        ]
        .value_counts()
        .sort_index()
        .rename("customers_all")
        .to_frame()
    )

    aligned_matched_full = (
        clustered_matched[
            "cluster_matched"
        ]
        .map(mapping)
    )

    clustered_matched[
        "cluster_matched_aligned"
    ] = aligned_matched_full

    sizes_matched = (
        clustered_matched[
            "cluster_matched_aligned"
        ]
        .value_counts()
        .sort_index()
        .rename("customers_matched_only")
        .to_frame()
    )

    size_compare = (
        sizes_all.join(
            sizes_matched,
            how="outer",
        )
        .fillna(0)
        .astype(int)
    )

    size_compare[
        "difference"
    ] = (
        size_compare[
            "customers_matched_only"
        ]
        - size_compare[
            "customers_all"
        ]
    )

    profile_all = median_policy_profile(
        clustered_all,
        "cluster_all",
    )

    profile_matched = median_policy_profile(
        clustered_matched,
        "cluster_matched_aligned",
    )

    profile_compare = (
        profile_all.add_suffix(
            "_all"
        )
        .join(
            profile_matched.add_suffix(
                "_matched_only"
            ),
            how="outer",
        )
    )

    migration = pd.crosstab(
        common["cluster_all"],
        common[
            "cluster_matched_aligned"
        ],
    )

    changed_customers = (
        common[
            ~common[
                "same_cluster_after_alignment"
            ]
        ]
        .sort_values(
            "monetary_difference",
            ascending=False,
        )
    )

    summary = pd.DataFrame(
        [
            (
                "customers_all_policy",
                len(features_all),
            ),
            (
                "customers_matched_only_policy",
                len(features_matched),
            ),
            (
                "customers_removed_all_policy",
                removed_all,
            ),
            (
                "customers_removed_matched_only_policy",
                removed_matched,
            ),
            (
                "customers_common_to_both",
                len(common),
            ),
            (
                "customers_only_in_all",
                len(all_only_ids),
            ),
            (
                "customers_only_in_matched_only",
                len(matched_only_ids),
            ),
            (
                "adjusted_rand_index",
                round(
                    ari,
                    6,
                ),
            ),
            (
                "aligned_assignment_agreement_pct",
                round(
                    agreement
                    * 100,
                    4,
                ),
            ),
            (
                "common_customers_changing_cluster",
                int(
                    (
                        ~common[
                            "same_cluster_after_alignment"
                        ]
                    ).sum()
                ),
            ),
        ],
        columns=[
            "metric",
            "value",
        ],
    )

    sensitivity_path = (
        OUTPUT_DIR
        / "manual_credit_cluster_sensitivity.json"
    )

    export_frame = pd.DataFrame(
        [
            {
                "metric": row["metric"],
                "value": row["value"],
            }
            for _, row in summary.iterrows()
        ]
    )

    export_frame.to_json(
        sensitivity_path,
        orient="records",
        indent=2,
    )

    body = (
        "MANUAL-CREDIT POLICY → k=3 SENSITIVITY\n"
        + "-" * 80
        + "\n"
        + summary.to_string(
            index=False
        )
        + "\n\nBEST LABEL ALIGNMENT\n"
        + "-" * 80
        + "\n"
        + pd.DataFrame(
            [
                {
                    "matched_only_cluster": int(source),
                    "aligned_all_cluster": int(target),
                    "aligned_segment": K3_SEGMENT_NAMES.get(
                        int(target),
                        f"Cluster {int(target)}",
                    ),
                }
                for source, target in sorted(
                    mapping.items()
                )
            ]
        ).to_string(
            index=False
        )
        + "\n\nCLUSTER SIZE COMPARISON\n"
        + "-" * 80
        + "\n"
        + size_compare.to_string()
        + "\n\nCOMMON-CUSTOMER MIGRATION MATRIX\n"
        + "-" * 80
        + "\n"
        + migration.to_string()
        + "\n\nMEDIAN PROFILE COMPARISON\n"
        + "-" * 80
        + "\n"
        + profile_compare.to_string()
        + "\n\nPOLICY-SPECIFIC CUSTOMER IDS\n"
        + "-" * 80
        + "\nAll-policy only: "
        + (
            ", ".join(
                str(value)
                for value in all_only_ids
            )
            if all_only_ids
            else "none"
        )
        + "\nMatched-only only: "
        + (
            ", ".join(
                str(value)
                for value in matched_only_ids
            )
            if matched_only_ids
            else "none"
        )
        + "\n\nCHANGED COMMON-CUSTOMER ASSIGNMENTS\n"
        + "-" * 80
        + "\n"
        + (
            changed_customers[
                [
                    "CustomerID",
                    "cluster_all",
                    "cluster_matched_aligned",
                    "net_monetary_all",
                    "net_monetary_matched",
                    "monetary_difference",
                ]
            ]
            .head(30)
            .to_string(
                index=False
            )
            if not changed_customers.empty
            else (
                "No common customers changed "
                "aligned k=3 assignment."
            )
        )
        + "\n\nOUTPUT\n"
        + "-" * 80
        + "\n"
        + relative_output_path(
            sensitivity_path
        )
    )

    print(body)

    update_report_section(
        "POLICY CLUSTER SENSITIVITY",
        body,
    )

    return {
        "summary": summary,
        "mapping": mapping,
        "size_compare": size_compare,
        "migration": migration,
        "profile_compare": profile_compare,
        "changed_customers": changed_customers,
        "output": sensitivity_path,
    }


# ============================================================
# 20. VISUALIZATIONS
# ============================================================


def save_cluster_customer_revenue_share(features):
    """One-panel paired bars contrasting customer and revenue share."""

    configure_plot_style()

    ordered_segments = K3_SEGMENT_ORDER

    summary = (
        features.groupby(
            "segment_k3"
        )
        .agg(
            customers=("CustomerID", "size"),
            net_revenue=("net_monetary", "sum"),
        )
        .reindex(
            ordered_segments
        )
    )

    summary["customer_pct"] = (
        summary["customers"]
        / summary["customers"].sum()
        * 100
    )

    summary["revenue_pct"] = (
        summary["net_revenue"]
        / summary["net_revenue"].sum()
        * 100
    )

    x = np.arange(
        len(
            ordered_segments
        )
    )

    width = 0.34

    figure, axis = plt.subplots(
        figsize=(10.6, 5.8)
    )

    segment_colors = [
        SEGMENT_COLORS[segment]
        for segment in ordered_segments
    ]

    bars_customers = axis.bar(
        x - width / 2,
        summary["customer_pct"],
        width,
        label="Customers",
        color=segment_colors,
        alpha=0.35,
        edgecolor=segment_colors,
        linewidth=1.6,
    )

    bars_revenue = axis.bar(
        x + width / 2,
        summary["revenue_pct"],
        width,
        label="Net revenue",
        color=segment_colors,
        alpha=1.0,
        edgecolor=SITE_BG,
        linewidth=0.8,
    )

    axis.set_xticks(
        x
    )

    axis.set_xticklabels(
        ordered_segments
    )

    axis.set_ylabel(
        "Share (%)"
    )

    axis.set_title(
        "Customer Share vs Net Revenue Share"
    )

    style_axis(
        axis
    )

    axis.set_ylim(
        0,
        100,
    )

    axis.text(
        0.985,
        0.975,
        "Muted = customers   |   Solid = net revenue",
        transform=axis.transAxes,
        ha="right",
        va="top",
        color=SITE_TEXT,
        fontsize=FIGURE_LEGEND_SIZE,
    )

    axis.bar_label(
        bars_customers,
        fmt="%.1f%%",
        padding=3,
        color=SITE_TEXT,
        fontsize=11,
    )

    axis.bar_label(
        bars_revenue,
        fmt="%.1f%%",
        padding=3,
        color=SITE_TEXT,
        fontsize=11,
    )

    figure.tight_layout()

    path = (
        FIGURE_DIR
        / "cluster_customer_revenue_share_k3.png"
    )

    figure.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return path


def save_cluster_lifecycle_scatter(features):
    """Lifecycle scatter with one-time diagonal explicitly identified."""

    configure_plot_style()

    figure, axis = plt.subplots(
        figsize=(11.4, 8.2)
    )

    ordered_segments = K3_SEGMENT_ORDER

    for segment in ordered_segments:
        subset = features[
            features[
                "segment_k3"
            ].eq(
                segment
            )
        ]

        axis.scatter(
            subset["tenure_days"],
            subset["recency_days"],
            s=20,
            alpha=0.50,
            label=segment,
            color=SEGMENT_COLORS[
                segment
            ],
            edgecolors="none",
        )

    limit = max(
        float(
            features[
                "tenure_days"
            ].max()
        ),
        float(
            features[
                "recency_days"
            ].max()
        ),
    )

    axis.plot(
        [0, limit],
        [0, limit],
        linestyle="--",
        linewidth=1.5,
        color=SITE_HEADING,
        alpha=0.95,
    )

    axis.annotate(
        "one-time buyers\n(recency = tenure)",
        xy=(350, 350),
        xycoords="data",
        xytext=(0.22, 0.72),
        textcoords="axes fraction",
        color=SITE_HEADING,
        fontsize=FIGURE_ANNOTATION_SIZE,
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": SITE_BG,
            "edgecolor": SITE_ACCENT,
            "linewidth": 0.8,
            "alpha": 0.96,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": SITE_HEADING,
            "linewidth": 1.3,
            "shrinkA": 6,
            "shrinkB": 4,
        },
    )

    axis.set_title(
        "Customer Lifecycle Stages"
    )

    axis.set_xlabel(
        "Tenure (days)"
    )

    axis.set_ylabel(
        "Recency (days since last purchase)"
    )

    style_axis(
        axis,
        grid_axis="both",
    )

    legend = axis.legend(
        frameon=True,
        markerscale=2.8,
        loc="upper left",
        facecolor=SITE_BG,
        edgecolor=SITE_ACCENT,
        framealpha=0.95,
    )

    for handle, segment in zip(
        legend.legend_handles,
        ordered_segments,
    ):
        handle.set_alpha(
            1.0
        )
        handle.set_facecolor(
            SEGMENT_COLORS[
                segment
            ]
        )
        handle.set_edgecolor(
            SEGMENT_COLORS[
                segment
            ]
        )

    figure.tight_layout()

    path = (
        FIGURE_DIR
        / "cluster_lifecycle_scatter_k3.png"
    )

    figure.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return path


def save_k3_to_k5_flow(features):
    """Show how three lifecycle stages split into five action segments."""

    configure_plot_style()

    stages = K3_SEGMENT_ORDER
    actions = K5_SEGMENT_ORDER

    counts = pd.crosstab(
        features["segment_k3"],
        features["segment_k5"],
    ).reindex(
        index=stages,
        columns=actions,
        fill_value=0,
    )

    shares = counts.div(
        counts.sum(
            axis=1
        ),
        axis=0,
    ) * 100

    figure, axis = plt.subplots(
        figsize=(10.8, 5.8)
    )

    bottom = np.zeros(
        len(stages)
    )

    for action in actions:
        values = shares[
            action
        ].to_numpy()

        axis.bar(
            stages,
            values,
            bottom=bottom,
            label=action,
            color=SEGMENT_COLORS[
                action
            ],
        )

        for index, value in enumerate(
            values
        ):
            if value >= 8:
                axis.text(
                    index,
                    bottom[index]
                    + value / 2,
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    color=SITE_BG if value > 11 else "white",
                    fontsize=11,
                    fontweight="bold",
                )

        bottom += values

    axis.set_ylim(
        0,
        100,
    )

    axis.set_ylabel(
        "Share of lifecycle stage (%)"
    )

    axis.set_title(
        "Three Lifecycle Stages → Five Business Actions"
    )

    style_axis(
        axis
    )

    axis.legend(
        frameon=True,
        bbox_to_anchor=(
            1.02,
            1,
        ),
        loc="upper left",
    )

    figure.tight_layout()

    path = (
        FIGURE_DIR
        / "cluster_k3_to_k5_flow.png"
    )

    figure.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return path


def run_visualizations(clustered):
    """Create the complete final page figure set."""

    print_section(
        "VISUALIZATIONS"
    )

    print(
        "Scatter annotation placement: axes fraction (0.22, 0.72) — hard-fix version"
    )

    stale_heatmap = (
        FIGURE_DIR
        / "cluster_profile_heatmap_k3.png"
    )

    if stale_heatmap.exists():
        stale_heatmap.unlink()

    features = (
        clustered[
            "features"
        ].copy()
    )

    share_path = (
        save_cluster_customer_revenue_share(
            features
        )
    )

    lifecycle_path = (
        save_cluster_lifecycle_scatter(
            features
        )
    )

    flow_path = (
        save_k3_to_k5_flow(
            features
        )
    )

    heatmap_path = (
        save_profile_heatmap_k5(
            features
        )
    )

    body = (
        "FINAL PAGE FIGURES\n"
        + "-" * 80
        + f"\n{relative_output_path(lifecycle_path)}"
        + f"\n{relative_output_path(share_path)}"
        + f"\n{relative_output_path(heatmap_path)}"
        + f"\n{relative_output_path(flow_path)}"
        + "\n"
        + relative_output_path(
            FIGURE_DIR
            / "cluster_diagnostics_elbow_silhouette.png"
        )
        + "\n"
        + relative_output_path(
            FIGURE_DIR
            / "cluster_diagnostics_stability.png"
        )
        + "\nDeleted stale figure: outputs/figures/cluster_profile_heatmap_k3.png (if present)."
    )

    print(
        body
    )

    update_report_section(
        "VISUALIZATIONS",
        body,
    )

    return {
        "lifecycle_scatter": lifecycle_path,
        "customer_revenue_share": share_path,
        "k5_profile_heatmap": heatmap_path,
        "k3_to_k5_flow": flow_path,
    }


# ============================================================
# 21. EXPORTS
# ============================================================


def cluster_summary_for_export(features, cluster_column, segment_column):
    """Build named compact summaries for website/report use."""

    summary = (
        features.groupby(
            [
                cluster_column,
                segment_column,
            ],
            as_index=False,
        )
        .agg(
            customers=("CustomerID", "size"),
            net_revenue=("net_monetary", "sum"),
            recency_mean=("recency_days", "mean"),
            recency_median=("recency_days", "median"),
            tenure_mean=("tenure_days", "mean"),
            tenure_median=("tenure_days", "median"),
            frequency_mean=("frequency", "mean"),
            frequency_median=("frequency", "median"),
            monetary_mean=("net_monetary", "mean"),
            monetary_median=("net_monetary", "median"),
            avg_order_value_mean=("avg_order_value", "mean"),
            avg_order_value_median=("avg_order_value", "median"),
            distinct_products_mean=("distinct_products", "mean"),
            distinct_products_median=("distinct_products", "median"),
            return_rate_mean=("return_rate", "mean"),
            return_rate_median=("return_rate", "median"),
            one_time_pct=("one_time_account", "mean"),
            uk_pct=(
                "primary_country",
                lambda series: (
                    series.eq(
                        "United Kingdom"
                    ).mean()
                ),
            ),
        )
    )

    summary["customer_pct"] = (
        summary["customers"]
        / summary["customers"].sum()
        * 100
    )

    summary["revenue_pct"] = (
        summary["net_revenue"]
        / summary["net_revenue"].sum()
        * 100
    )

    summary["one_time_pct"] *= 100
    summary["uk_pct"] *= 100

    return summary


def scalar_from_summary(summary, metric):
    """Read one numeric policy-sensitivity metric safely."""

    row = summary.loc[
        summary["metric"].eq(
            metric
        ),
        "value",
    ]

    if row.empty:
        return None

    value = row.iloc[0]

    try:
        return float(
            value
        )
    except (
        TypeError,
        ValueError,
    ):
        return value


def build_page_numbers(
    clustered,
    cleaned,
    diagnostics,
    policy_sensitivity,
):
    """Build one authoritative JSON object for every number used in the page."""

    features = (
        clustered[
            "features"
        ].copy()
    )

    summary_k3 = (
        cluster_summary_for_export(
            features,
            "cluster_k3",
            "segment_k3",
        )
    )

    summary_k5 = (
        cluster_summary_for_export(
            features,
            "cluster_k5",
            "segment_k5",
        )
    )

    baseline = build_rfm_baseline(
        features
    )

    rfm_frame = pd.DataFrame(
        {
            "segment_k3": (
                features[
                    "segment_k3"
                ].reset_index(
                    drop=True
                )
            ),
            "rfm_score": (
                baseline[
                    "rfm_score"
                ].reset_index(
                    drop=True
                )
            ),
        }
    )

    rfm_ranges = {}

    for segment in list(
        K3_SEGMENT_NAMES.values()
    ):
        scores = rfm_frame.loc[
            rfm_frame[
                "segment_k3"
            ].eq(
                segment
            ),
            "rfm_score",
        ]

        rfm_ranges[
            segment
        ] = {
            "minimum": int(
                scores.min()
            ),
            "maximum": int(
                scores.max()
            ),
            "distribution": {
                str(
                    int(score)
                ): int(count)
                for score, count in (
                    scores.value_counts()
                    .sort_index()
                    .items()
                )
            },
        }

    diagnostic_results = (
        diagnostics[
            "results"
        ]
    )

    k3_diagnostic = (
        diagnostic_results.loc[
            diagnostic_results[
                "k"
            ].eq(3)
        ]
        .iloc[0]
    )

    cleaning_audit = (
        cleaned[
            "cleaning_audit"
        ]
    )

    product_summary = (
        cleaned[
            "product_summary"
        ].set_index(
            "metric"
        )[
            "value"
        ]
    )

    missing_customer_audit = (
        cleaned[
            "missing_customer_audit"
        ].set_index(
            "group"
        )
    )

    missing_customer_id_value_pct = float(
        missing_customer_audit.loc[
            "missing_customer_id",
            "pct_gross_value",
        ]
    )

    same_day_examples = (
        cleaned[
            "same_day_errors"
        ]
        .sort_values(
            "purchase_qty",
            ascending=False,
        )
        .head(2)
        .copy()
    )

    same_day_cancelled_order_examples = [
        {
            "customer_id": int(
                row.CustomerID
            ),
            "units": int(
                row.purchase_qty
            ),
            "purchase_value": round(
                float(
                    row.purchase_value
                ),
                2,
            ),
        }
        for row in same_day_examples.itertuples()
    ]

    raw_row = (
        cleaning_audit.loc[
            cleaning_audit[
                "step"
            ].eq(
                "raw concatenated sheets"
            )
        ].iloc[0]
    )

    dedup_row = (
        cleaning_audit.loc[
            cleaning_audit[
                "step"
            ].eq(
                "after exact deduplication"
            )
        ].iloc[0]
    )

    missing_row = (
        cleaning_audit.loc[
            cleaning_audit[
                "step"
            ].eq(
                "after dropping missing CustomerID"
            )
        ].iloc[0]
    )

    price_row = (
        cleaning_audit.loc[
            cleaning_audit[
                "step"
            ].eq(
                "after removing UnitPrice <= 0"
            )
        ].iloc[0]
    )

    manual_summary = (
        policy_sensitivity[
            "summary"
        ]
    )

    page_numbers = {
        "analysis": {
            "analysis_end_date": str(
                ANALYSIS_END_DATE.date()
            ),
            "manual_credit_policy": (
                MANUAL_CREDIT_POLICY
            ),
            "customer_count": int(
                len(features)
            ),
            "net_revenue": round(
                float(
                    features[
                        "net_monetary"
                    ].sum()
                ),
                2,
            ),
            "one_time_accounts": int(
                features[
                    "one_time_account"
                ].sum()
            ),
            "one_time_account_pct": round(
                float(
                    features[
                        "one_time_account"
                    ].mean()
                    * 100
                ),
                4,
            ),
        },
        "cleaning": {
            "raw_rows": int(
                raw_row["rows"]
            ),
            "deduplicated_rows": int(
                dedup_row["rows"]
            ),
            "exact_duplicate_rows_removed": int(
                dedup_row[
                    "rows_removed"
                ]
            ),
            "missing_customer_id_rows_removed": int(
                missing_row[
                    "rows_removed"
                ]
            ),
            "missing_customer_id_pct_of_deduplicated_rows": round(
                float(
                    missing_row[
                        "rows_removed"
                    ]
                    / dedup_row[
                        "rows"
                    ]
                    * 100
                ),
                4,
            ),
            "missing_customer_id_value_pct": round(
                missing_customer_id_value_pct,
                4,
            ),
            "same_day_cancelled_order_examples": (
                same_day_cancelled_order_examples
            ),
            "unitprice_nonpositive_rows_removed": int(
                price_row[
                    "rows_removed"
                ]
            ),
            "same_day_full_cancel_pairs_removed": int(
                product_summary[
                    "same_day_full_cancel_pairs_removed"
                ]
            ),
            "same_day_purchase_value_removed": round(
                float(
                    product_summary[
                        "same_day_purchase_value_removed"
                    ]
                ),
                2,
            ),
            "remaining_product_cancellation_rows": int(
                product_summary[
                    "remaining_product_cancellation_rows"
                ]
            ),
            "remaining_cancelled_units": int(
                product_summary[
                    "remaining_cancelled_units"
                ]
            ),
            "matched_cancelled_units": int(
                product_summary[
                    "matched_units"
                ]
            ),
            "unmatched_cancelled_units": int(
                product_summary[
                    "unmatched_units"
                ]
            ),
        },
        "diagnostics": {
            "k3_silhouette": round(
                float(
                    k3_diagnostic[
                        "silhouette"
                    ]
                ),
                6,
            ),
            "k3_davies_bouldin": round(
                float(
                    k3_diagnostic[
                        "davies_bouldin"
                    ]
                ),
                6,
            ),
            "k3_calinski_harabasz": round(
                float(
                    k3_diagnostic[
                        "calinski_harabasz"
                    ]
                ),
                6,
            ),
            "k3_seed_ari": round(
                float(
                    k3_diagnostic[
                        "seed_ari"
                    ]
                ),
                6,
            ),
            "k3_bootstrap_ari": round(
                float(
                    k3_diagnostic[
                        "bootstrap_ari"
                    ]
                ),
                6,
            ),
            "ward_vs_kmeans_ari": round(
                float(
                    diagnostics[
                        "ward_ari"
                    ]
                ),
                6,
            ),
        },
        "policy_sensitivity": {
            "adjusted_rand_index": scalar_from_summary(
                manual_summary,
                "adjusted_rand_index",
            ),
            "aligned_assignment_agreement_pct": scalar_from_summary(
                manual_summary,
                "aligned_assignment_agreement_pct",
            ),
            "common_customers_changing_cluster": scalar_from_summary(
                manual_summary,
                "common_customers_changing_cluster",
            ),
            "customers_only_in_matched_only": scalar_from_summary(
                manual_summary,
                "customers_only_in_matched_only",
            ),
        },
        "k3_segments": {},
        "k5_segments": {},
        "rfm_ranges_by_k3_segment": (
            rfm_ranges
        ),
    }

    for _, row in summary_k3.iterrows():
        segment = str(
            row["segment_k3"]
        )

        page_numbers[
            "k3_segments"
        ][segment] = {
            "customers": int(
                row["customers"]
            ),
            "customer_pct": round(
                float(
                    row[
                        "customer_pct"
                    ]
                ),
                4,
            ),
            "net_revenue": round(
                float(
                    row[
                        "net_revenue"
                    ]
                ),
                2,
            ),
            "revenue_pct": round(
                float(
                    row[
                        "revenue_pct"
                    ]
                ),
                4,
            ),
            "recency_median": float(
                row[
                    "recency_median"
                ]
            ),
            "tenure_median": float(
                row[
                    "tenure_median"
                ]
            ),
            "frequency_median": float(
                row[
                    "frequency_median"
                ]
            ),
            "monetary_median": round(
                float(
                    row[
                        "monetary_median"
                    ]
                ),
                2,
            ),
            "avg_order_value_median": round(
                float(
                    row[
                        "avg_order_value_median"
                    ]
                ),
                2,
            ),
            "one_time_pct": round(
                float(
                    row[
                        "one_time_pct"
                    ]
                ),
                4,
            ),
        }

    for _, row in summary_k5.iterrows():
        segment = str(
            row["segment_k5"]
        )

        page_numbers[
            "k5_segments"
        ][segment] = {
            "customers": int(
                row["customers"]
            ),
            "customer_pct": round(
                float(
                    row[
                        "customer_pct"
                    ]
                ),
                4,
            ),
            "net_revenue": round(
                float(
                    row[
                        "net_revenue"
                    ]
                ),
                2,
            ),
            "revenue_pct": round(
                float(
                    row[
                        "revenue_pct"
                    ]
                ),
                4,
            ),
            "recency_median": float(
                row[
                    "recency_median"
                ]
            ),
            "tenure_median": float(
                row[
                    "tenure_median"
                ]
            ),
            "frequency_median": float(
                row[
                    "frequency_median"
                ]
            ),
            "monetary_median": round(
                float(
                    row[
                        "monetary_median"
                    ]
                ),
                2,
            ),
            "avg_order_value_median": round(
                float(
                    row[
                        "avg_order_value_median"
                    ]
                ),
                2,
            ),
            "one_time_pct": round(
                float(
                    row[
                        "one_time_pct"
                    ]
                ),
                4,
            ),
        }

    return page_numbers


def run_exports(
    clustered,
    cleaned,
    diagnostics,
    policy_sensitivity,
):
    """Write final machine-readable outputs for the page."""

    print_section(
        "EXPORTS"
    )

    features = (
        clustered[
            "features"
        ].copy()
    )

    summary_k3 = (
        cluster_summary_for_export(
            features,
            "cluster_k3",
            "segment_k3",
        )
    )

    summary_k5 = (
        cluster_summary_for_export(
            features,
            "cluster_k5",
            "segment_k5",
        )
    )

    split = pd.crosstab(
        features["segment_k3"],
        features["segment_k5"],
    ).reindex(
        index=K3_SEGMENT_ORDER,
        columns=K5_SEGMENT_ORDER,
        fill_value=0,
    )

    k3_path = (
        OUTPUT_DIR
        / "cluster_summary_k3.json"
    )

    k5_path = (
        OUTPUT_DIR
        / "cluster_summary_k5.json"
    )

    split_path = (
        OUTPUT_DIR
        / "cluster_k3_to_k5.json"
    )

    metadata_path = (
        OUTPUT_DIR
        / "analysis_metadata.json"
    )

    page_numbers_path = (
        OUTPUT_DIR
        / "page_numbers.json"
    )

    summary_k3.to_json(
        k3_path,
        orient="records",
        indent=2,
    )

    summary_k5.to_json(
        k5_path,
        orient="records",
        indent=2,
    )

    split.reset_index().to_json(
        split_path,
        orient="records",
        indent=2,
    )

    metadata = pd.Series(
        {
            "manual_credit_policy": (
                MANUAL_CREDIT_POLICY
            ),
            "analysis_end_date": str(
                ANALYSIS_END_DATE.date()
            ),
            "customer_count": int(
                len(features)
            ),
            "primary_view": (
                "Three lifecycle stages"
            ),
            "business_view": (
                "Five action segments"
            ),
            "raw_cache_file": (
                relative_output_path(
                    RAW_CACHE_FILE
                )
            ),
            "feature_file": (
                relative_output_path(
                    FEATURE_FILE
                )
            ),
        }
    )

    metadata.to_json(
        metadata_path,
        indent=2,
    )

    page_numbers = build_page_numbers(
        clustered,
        cleaned,
        diagnostics,
        policy_sensitivity,
    )

    pd.Series(
        page_numbers
    ).to_json(
        page_numbers_path,
        indent=2,
    )

    body = (
        "FINAL PAGE EXPORTS\n"
        + "-" * 80
        + f"\n{relative_output_path(k3_path)}"
        + f"\n{relative_output_path(k5_path)}"
        + f"\n{relative_output_path(split_path)}"
        + f"\n{relative_output_path(metadata_path)}"
        + f"\n{relative_output_path(page_numbers_path)}"
        + "\n"
        + f"Manual-credit policy used: {MANUAL_CREDIT_POLICY}"
        + "\n"
        + "page_numbers.json is the authoritative numerical source "
        + "for the write-up."
    )

    print(
        body
    )

    update_report_section(
        "EXPORTS",
        body,
    )

    return {
        "cluster_summary_k3": k3_path,
        "cluster_summary_k5": k5_path,
        "cluster_split": split_path,
        "metadata": metadata_path,
        "page_numbers": page_numbers_path,
    }


# ============================================================
# 22. MAIN
# ============================================================

if __name__ == "__main__":
    if RESET_REPORT_ON_RUN:
        reset_report()

    configure_plot_style()

    data = (
        load_project_data()
        if project_data_needed()
        else None
    )

    if RUN_FILE_AUDIT:
        run_file_audit(
            data
        )

    if RUN_SOURCE_COMPARISON:
        run_source_comparison(
            data
        )

    if RUN_TRANSACTION_AUDIT:
        run_transaction_audit(
            data
        )

    if RUN_DATE_WINDOW_AUDIT:
        run_date_window_audit(
            data
        )

    if RUN_CUSTOMER_STRUCTURE_AUDIT:
        run_customer_structure_audit(
            data
        )

    if RUN_CLEANING_DECISION_AUDIT:
        run_cleaning_decision_audit(
            data
        )

    if RUN_CANCELLATION_PRODUCT_CODE_AUDIT:
        run_cancellation_product_code_audit(
            data
        )

    cleaned = None
    features = None
    diagnostics = None
    clustered = None
    policy_sensitivity = None

    if RUN_CLEANING:
        cleaned = run_cleaning(
            data
        )

    if RUN_FEATURE_ENGINEERING:
        if cleaned is None:
            cleaned = run_cleaning(
                data
            )

        features = run_feature_engineering(
            cleaned
        )

    if RUN_FEATURE_DIAGNOSTICS:
        if features is None:
            if cleaned is None:
                cleaned = run_cleaning(
                    data
                )

            features = run_feature_engineering(
                cleaned
            )

        run_feature_diagnostics(
            features
        )

    if RUN_CLUSTER_DIAGNOSTICS:
        if features is None:
            if cleaned is None:
                cleaned = run_cleaning(
                    data
                )

            features = run_feature_engineering(
                cleaned
            )

        diagnostics = run_cluster_diagnostics(
            features
        )

    if RUN_FINAL_CLUSTERING:
        if features is None:
            if cleaned is None:
                cleaned = run_cleaning(
                    data
                )

            features = run_feature_engineering(
                cleaned
            )

        clustered = run_final_clustering(
            features
        )

    if RUN_CLUSTER_PROFILES:
        if clustered is None:
            if features is None:
                if cleaned is None:
                    cleaned = run_cleaning(
                        data
                    )

                features = run_feature_engineering(
                    cleaned
                )

            clustered = run_final_clustering(
                features
            )

        run_cluster_profiles(
            clustered
        )

    if RUN_MANUAL_CREDIT_POLICY_COMPARISON:
        if cleaned is None:
            cleaned = run_cleaning(
                data
            )

        run_manual_credit_policy_comparison(
            cleaned
        )

    if RUN_POLICY_CLUSTER_SENSITIVITY:
        if cleaned is None:
            cleaned = run_cleaning(
                data
            )

        policy_sensitivity = (
            run_policy_cluster_sensitivity(
                cleaned
            )
        )

    if RUN_VISUALIZATIONS:
        if clustered is None:
            if features is None:
                if cleaned is None:
                    cleaned = run_cleaning(
                        data
                    )

                features = run_feature_engineering(
                    cleaned
                )

            clustered = run_final_clustering(
                features
            )

        run_visualizations(
            clustered
        )

    if RUN_EXPORTS:
        if cleaned is None:
            cleaned = run_cleaning(
                data
            )

        if diagnostics is None:
            if features is None:
                features = run_feature_engineering(
                    cleaned
                )

            diagnostics = run_cluster_diagnostics(
                features
            )

        if clustered is None:
            if features is None:
                features = run_feature_engineering(
                    cleaned
                )

            clustered = run_final_clustering(
                features
            )

        if policy_sensitivity is None:
            policy_sensitivity = (
                run_policy_cluster_sensitivity(
                    cleaned
                )
            )

        run_exports(
            clustered,
            cleaned,
            diagnostics,
            policy_sensitivity,
        )

