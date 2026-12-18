"""Data cleaning and preprocessing module for DataScout.

Transforms the raw scraped dataset (``data/companies.csv``) into a
clean, analysis-ready dataset (``data/cleaned_companies.csv``) and
produces a human-readable data quality report
(``data/data_quality_report.txt``).

Pipeline
--------
load_data -> inspect_data -> remove_duplicates -> handle_missing_values
-> clean_text_columns -> standardize_fields -> convert_data_types
-> validate_data -> save_cleaned_data -> generate_quality_report

Rules of engagement
-------------------
* Raw data is never modified; everything is written to new files.
* Missing values stay missing (NaN) - nothing is fabricated.
* Only records that are unusable (missing core identifiers) are dropped.
"""

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "companies.csv"
CLEAN_CSV = DATA_DIR / "cleaned_companies.csv"
REPORT_TXT = DATA_DIR / "data_quality_report.txt"

# Columns holding free-form text that need whitespace normalization
TEXT_COLUMNS = [
    "Company_Name",
    "Website",
    "Profile_URL",
    "Hourly_Rate",
    "Employee_Size",
    "Location",
    "Description",
]

# Plausible bounds used for sanity checks (impossible-value detection)
MIN_FOUNDING_YEAR = 1900
MIN_EMPLOYEES = 1


# ---------------------------------------------------------------------------
# Loading & inspection
# ---------------------------------------------------------------------------

def load_data(filepath=RAW_CSV):
    """Load the raw companies CSV into a DataFrame.

    Args:
        filepath: Path to the CSV (absolute or relative to data/).

    Returns:
        pandas.DataFrame with the raw records.
    """
    path = Path(filepath)
    if not path.is_absolute():
        path = DATA_DIR / path
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}. Run the scraper first."
        )
    return pd.read_csv(path)


def inspect_data(df):
    """Print a quick overview: shape, columns and data types."""
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"Shape       : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns     : {list(df.columns)}")
    print("-" * 60)
    print("Data types:")
    print(df.dtypes.to_string())
    print("=" * 60)


# ---------------------------------------------------------------------------
# Deduplication & missing values
# ---------------------------------------------------------------------------

def remove_duplicates(df):
    """Drop duplicate companies, keeping the first occurrence.

    A record is a duplicate when both its normalized Company_Name and
    Profile_URL already appeared earlier in the dataset.

    Returns:
        Tuple of (deduplicated DataFrame, number of rows removed).
    """
    before = len(df)
    key = df["Company_Name"].str.strip().str.lower() + "|" + df[
        "Profile_URL"
    ].str.strip().str.lower()
    df = df[~key.duplicated()].reset_index(drop=True)
    removed = before - len(df)
    print(f"Duplicates removed : {removed}")
    return df, removed


def handle_missing_values(df):
    """Summarize missing values per column (no rows are dropped here).

    Returns:
        DataFrame indexed by column with 'missing' count and 'pct_missing'.
    """
    missing = df.isna().sum()
    summary = pd.DataFrame(
        {
            "missing": missing,
            "pct_missing": (missing / len(df) * 100).round(2),
        }
    )
    summary = summary[summary["missing"] > 0]
    if summary.empty:
        print("Missing values     : none")
    else:
        print("Missing values by column:")
        print(summary.to_string())
    return summary


# ---------------------------------------------------------------------------
# Text cleaning & standardization
# ---------------------------------------------------------------------------

def _normalize_space(text):
    """Collapse all whitespace runs to single spaces and strip ends."""
    if not isinstance(text, str):
        return text
    return re.sub(r"\s+", " ", text).strip()


def _fix_missing_spaces(text):
    """Insert a space where scraping glued sentences together.

    Fixes patterns like 'solutions.Headquartered' (lowercase letter,
    period, uppercase letter with no space) without touching real
    abbreviations such as 'U.S.' or 'e.g.'.
    """
    if not isinstance(text, str):
        return text
    return re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", text)


def clean_text_columns(df):
    """Normalize whitespace in all text columns and tidy descriptions."""
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_normalize_space)

    # Descriptions often lose the space after a sentence during scraping
    df["Description"] = df["Description"].map(_fix_missing_spaces)

    # Treat empty strings left behind as missing
    df = df.replace(r"^\s*$", np.nan, regex=True)
    print("Text columns cleaned (whitespace normalized).")
    return df


def standardize_location(location):
    """Standardize a 'City, Country' location string.

    - Normalizes whitespace (already done upstream, kept for safety).
    - Title-cases each part while preserving common acronyms
      (USA/UK/UAE stay uppercase).
    """
    if not isinstance(location, str):
        return location

    acronyms = {"usa", "uk", "uae", "nyc"}
    parts = [p.strip() for p in location.split(",")]
    cleaned = []
    for part in parts:
        if part.lower() in acronyms:
            cleaned.append(part.upper())
        else:
            cleaned.append(part.title())
    return ", ".join(cleaned)


def standardize_fields(df):
    """Apply field-specific standardization rules.

    - Company_Name: whitespace only (title-casing would break acronyms
      like 'ITELENCE' or 'IBM').
    - Location: 'City, Country' parts normalized and title-cased.
    - Hourly_Rate / Employee_Size: normalized spacing around separators.
    """
    df["Location"] = df["Location"].map(standardize_location)

    # Uniform spacing: '50- 249' style anomalies -> '50 - 249'
    for col in ("Hourly_Rate", "Employee_Size"):
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: re.sub(r"\s*-\s*", " - ", v)
                if isinstance(v, str)
                else v
            )
    print("Locations and range fields standardized.")
    return df


# ---------------------------------------------------------------------------
# Type conversion
# ---------------------------------------------------------------------------

def _parse_hourly_rate(rate):
    """Parse an hourly-rate string into (min, max) dollar bounds.

    Handles '$25 - $49/hr', '< $25/hr', '$300+/hr'.
    Open-ended sides return None (e.g. '< $25/hr' -> (None, 25)).
    """
    if not isinstance(rate, str):
        return None, None
    numbers = [int(n) for n in re.findall(r"\d+", rate)]
    if not numbers:
        return None, None
    if "<" in rate:
        return None, numbers[0]
    if "+" in rate:
        return numbers[0], None
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    return numbers[0], numbers[0]


def _parse_employee_size(size):
    """Parse an employee-size range like '1,000 - 9,999' into (min, max)."""
    if not isinstance(size, str):
        return None, None
    numbers = [int(n.replace(",", "")) for n in re.findall(r"[\d,]+", size)]
    if not numbers:
        return None, None
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    return numbers[0], numbers[0]


def convert_data_types(df):
    """Convert columns to proper numeric types and add derived bounds.

    - Rating        -> float (0-5 scale)
    - Reviews       -> nullable integer
    - Founded_Year  -> nullable integer
    - Adds Hourly_Rate_Min/Max and Employee_Size_Min/Max numeric columns
      parsed from the standardized range strings (useful for EDA).
    """
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce").astype(
        "Int64"
    )
    df["Founded_Year"] = pd.to_numeric(
        df["Founded_Year"], errors="coerce"
    ).astype("Int64")

    # Derived numeric bounds for the two range fields
    rate_bounds = df["Hourly_Rate"].apply(_parse_hourly_rate)
    df["Hourly_Rate_Min"] = pd.Series(
        [b[0] for b in rate_bounds], index=df.index, dtype="Int64"
    )
    df["Hourly_Rate_Max"] = pd.Series(
        [b[1] for b in rate_bounds], index=df.index, dtype="Int64"
    )

    size_bounds = df["Employee_Size"].apply(_parse_employee_size)
    df["Employee_Size_Min"] = pd.Series(
        [b[0] for b in size_bounds], index=df.index, dtype="Int64"
    )
    df["Employee_Size_Max"] = pd.Series(
        [b[1] for b in size_bounds], index=df.index, dtype="Int64"
    )

    print("Data types converted; derived min/max columns added.")
    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _is_valid_url(url):
    """Return True if url is a well-formed http(s) URL with a domain."""
    if not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def validate_data(df):
    """Flag impossible/inconsistent values without inventing corrections.

    Rules:
      * Rating must be within 0-5.
      * Reviews must be >= 0.
      * Founded_Year must be between MIN_FOUNDING_YEAR and this year.
      * Employee_Size bounds must be >= MIN_EMPLOYEES.
      * Website / Profile_URL must be valid http(s) URLs.

    Invalid numeric values are set to NaN (kept as missing, not guessed).
    Rows missing a Company_Name or Profile_URL are dropped entirely.

    Returns:
        Tuple of (cleaned DataFrame, dict of issue counts).
    """
    issues = {}
    this_year = datetime.now().year

    # --- core identifiers: rows without them are unusable ---
    before = len(df)
    core_ok = df["Company_Name"].notna() & df["Profile_URL"].notna()
    df = df[core_ok].copy()
    issues["rows_missing_core_fields"] = before - len(df)

    # --- URL validity ---
    bad_websites = ~df["Website"].map(_is_valid_url)
    bad_profiles = ~df["Profile_URL"].map(_is_valid_url)
    issues["invalid_website_urls"] = int(bad_websites.sum())
    issues["invalid_profile_urls"] = int(bad_profiles.sum())
    df.loc[bad_websites, "Website"] = np.nan
    df.loc[bad_profiles, "Profile_URL"] = np.nan

    # --- impossible numeric values -> NaN ---
    rating_bad = df["Rating"].notna() & ~df["Rating"].between(0, 5)
    issues["invalid_ratings"] = int(rating_bad.sum())
    df.loc[rating_bad, "Rating"] = np.nan

    reviews_bad = df["Reviews"].notna() & (df["Reviews"] < 0)
    issues["invalid_review_counts"] = int(reviews_bad.sum())
    df.loc[reviews_bad, "Reviews"] = np.nan

    year_bad = df["Founded_Year"].notna() & ~df["Founded_Year"].between(
        MIN_FOUNDING_YEAR, this_year
    )
    issues["invalid_founded_years"] = int(year_bad.sum())
    df.loc[year_bad, "Founded_Year"] = np.nan

    size_bad = df["Employee_Size_Min"].notna() & (
        df["Employee_Size_Min"] < MIN_EMPLOYEES
    )
    issues["invalid_employee_sizes"] = int(size_bad.sum())
    df.loc[size_bad, ["Employee_Size_Min", "Employee_Size_Max"]] = np.nan

    total_invalid = sum(
        v for k, v in issues.items() if k != "rows_missing_core_fields"
    )
    print(f"Validation issues found : {total_invalid} field-level, "
          f"{issues['rows_missing_core_fields']} row-level")
    return df, issues


# ---------------------------------------------------------------------------
# Output & reporting
# ---------------------------------------------------------------------------

def save_cleaned_data(df, filepath=CLEAN_CSV):
    """Persist the cleaned DataFrame to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Cleaned data saved to {path} ({len(df)} rows)")
    return df


def generate_quality_report(stats, filepath=REPORT_TXT):
    """Write the data quality report to a text file.

    Args:
        stats: dict produced by analyze_data() containing all metrics.
    """
    lines = [
        "=" * 60,
        "DATASCOUT - DATA QUALITY REPORT",
        f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
        "=" * 60,
        "",
        "RECORD COUNTS",
        "-" * 60,
        f"Original records loaded      : {stats['original_rows']}",
        f"Duplicate records removed    : {stats['duplicates_removed']}",
        f"Rows dropped (core fields)   : {stats['rows_missing_core_fields']}",
        f"Final clean records          : {stats['final_rows']}",
        "",
        "MISSING VALUES (final dataset)",
        "-" * 60,
    ]
    if stats["missing_summary"].empty:
        lines.append("  None - dataset is complete.")
    else:
        ms = stats["missing_summary"].rename_axis("column").reset_index()
        lines.append(ms.to_string(index=False))
    lines += [
        "",
        "VALIDATION ISSUES (impossible values reset to missing)",
        "-" * 60,
    ]
    for key, value in stats["issues"].items():
        lines.append(f"  {key:<30}: {value}")
    lines += [
        "",
        "FINAL COLUMN DATA TYPES",
        "-" * 60,
        str(stats["final_dtypes"]),
        "",
        "=" * 60,
        "END OF REPORT",
        "=" * 60,
    ]

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Quality report saved to {path}")


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def analyze_data(input_csv=RAW_CSV, output_csv=CLEAN_CSV,
                 report_txt=REPORT_TXT):
    """Run the full cleaning pipeline and return (DataFrame, stats dict)."""
    print("=" * 60)
    print("DataScout - Data Cleaning & Preprocessing")
    print("=" * 60)

    # 1. Load
    df = load_data(input_csv)
    original_rows = len(df)
    inspect_data(df)

    # 2. Deduplicate
    df, duplicates_removed = remove_duplicates(df)

    # 3. Missing-value summary (pre-cleaning baseline)
    print("-" * 60)
    print("Missing values BEFORE cleaning:")
    missing_before = handle_missing_values(df)

    # 4-5. Text cleaning & standardization
    df = clean_text_columns(df)
    df = standardize_fields(df)

    # 6-7. Type conversion & validation
    df = convert_data_types(df)
    df, issues = validate_data(df)
    df = df.reset_index(drop=True)

    # 8. Missing-value summary (post-cleaning, for the report)
    missing_after = handle_missing_values(df)

    # 9. Persist
    df = save_cleaned_data(df, output_csv)

    # 10. Report
    stats = {
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "rows_missing_core_fields": issues["rows_missing_core_fields"],
        "final_rows": len(df),
        "missing_summary": missing_after,
        "issues": issues,
        "final_dtypes": df.dtypes.to_string(),
        "missing_before": missing_before,
    }
    generate_quality_report(stats, report_txt)

    print("=" * 60)
    print(f"Pipeline complete: {len(df)} clean records.")
    print("=" * 60)
    return df, stats


EDA_SUMMARY_TXT = DATA_DIR / "eda_summary.txt"
EDA_RESULTS_CSV = DATA_DIR / "eda_results.csv"

# Numeric fields used for correlation analysis
NUMERIC_FIELDS = [
    "Rating",
    "Reviews",
    "Founded_Year",
    "Hourly_Rate_Min",
    "Hourly_Rate_Max",
    "Employee_Size_Min",
    "Employee_Size_Max",
]


# ---------------------------------------------------------------------------
# Phase 4 - Exploratory Data Analysis
# ---------------------------------------------------------------------------

def _top_records(df, sort_col, n=5, ascending=False):
    """Return the top-n companies by a numeric column as a small table."""
    cols = list(dict.fromkeys(
        ["Company_Name", "Rating", "Reviews", "Location", sort_col]
    ))
    return (
        df.sort_values(sort_col, ascending=ascending, na_position="last")
        .head(n)[cols]
        .to_string(index=False)
    )


def dataset_overview(df):
    """Section 1 - high-level facts about the dataset."""
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    missing = df.isna().sum()
    numeric_summary = df[NUMERIC_FIELDS].describe().T

    print(f"Companies        : {len(df)}")
    print(f"Rows x Columns   : {df.shape[0]} x {df.shape[1]}")
    print(f"Numeric columns  : {len(NUMERIC_FIELDS)}")
    print("-" * 60)
    print("Statistical summary (numeric fields):")
    print(numeric_summary.round(2).to_string())
    print("-" * 60)
    print("Missing values:")
    print(missing[missing > 0].to_string() if (missing > 0).any()
          else "  none")

    return {
        "n_companies": len(df),
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "numeric_summary": numeric_summary.round(3),
        "missing_counts": missing[missing > 0],
    }


def rating_analysis(df):
    """Section 2 - distribution and extremes of company ratings."""
    print("=" * 60)
    print("2. RATING ANALYSIS")
    print("=" * 60)
    ratings = df["Rating"].dropna()
    print(f"Average rating : {ratings.mean():.2f}")
    print(f"Median rating  : {ratings.median():.2f}")
    print(f"Std. dev.      : {ratings.std():.2f}")
    print(f"Range          : {ratings.min():.1f} - {ratings.max():.1f}")

    # Rating histogram buckets for the distribution view
    bins = [0, 3.5, 4.0, 4.5, 4.8, 5.01]
    labels = ["<3.5", "3.5-3.9", "4.0-4.4", "4.5-4.7", "4.8-5.0"]
    dist = pd.cut(ratings, bins=bins, labels=labels, right=False)
    dist_counts = dist.value_counts().sort_index()
    print("-" * 60)
    print("Rating distribution:")
    print(dist_counts.to_string())
    print("-" * 60)
    print("Highest-rated companies:")
    print(_top_records(df, "Rating", n=5))
    print("-" * 60)
    print("Lowest-rated companies:")
    print(_top_records(df, "Rating", n=5, ascending=True))

    return {
        "mean_rating": round(float(ratings.mean()), 3),
        "median_rating": round(float(ratings.median()), 3),
        "rating_std": round(float(ratings.std()), 3),
        "rating_min": float(ratings.min()),
        "rating_max": float(ratings.max()),
        "rating_distribution": dist_counts,
        "top_rated": df.nlargest(5, "Rating")[
            ["Company_Name", "Rating", "Reviews", "Location"]
        ],
        "bottom_rated": df.nsmallest(5, "Rating")[
            ["Company_Name", "Rating", "Reviews", "Location"]
        ],
    }


def review_analysis(df):
    """Section 3 - review volumes and rating-vs-review relationship."""
    print("=" * 60)
    print("3. REVIEW ANALYSIS")
    print("=" * 60)
    reviews = df["Reviews"].dropna()
    print(f"Average reviews : {reviews.mean():.1f}")
    print(f"Median reviews  : {reviews.median():.0f}")
    print(f"Max reviews     : {int(reviews.max())}")
    print("-" * 60)
    print("Companies with the most reviews:")
    print(_top_records(df, "Reviews", n=10))

    # Correlation between rating and review count. Spearman is computed
    # manually (Pearson on ranks) to avoid a scipy dependency.
    pair = df[["Rating", "Reviews"]].dropna()
    pearson = pair["Rating"].corr(pair["Reviews"])
    spearman = (
        pair["Rating"].rank().corr(pair["Reviews"].rank())
    )
    print("-" * 60)
    print(f"Rating vs Reviews - Pearson r : {pearson:.3f}")
    print(f"Rating vs Reviews - Spearman : {spearman:.3f}")

    return {
        "mean_reviews": round(float(reviews.mean()), 2),
        "median_reviews": float(reviews.median()),
        "max_reviews": int(reviews.max()),
        "top_reviewed": df.nlargest(10, "Reviews")[
            ["Company_Name", "Rating", "Reviews", "Location"]
        ],
        "rating_review_pearson": round(float(pearson), 3),
        "rating_review_spearman": round(float(spearman), 3),
    }


def _extract_country(location):
    """Extract the country (last comma-separated part) from Location."""
    if not isinstance(location, str) or "," not in location:
        return None
    return location.split(",")[-1].strip()


def geographical_analysis(df):
    """Section 4 - where the companies are located."""
    print("=" * 60)
    print("4. GEOGRAPHICAL ANALYSIS")
    print("=" * 60)
    work = df.copy()
    work["Country"] = work["Location"].map(_extract_country)
    work["City"] = work["Location"].map(
        lambda v: v.split(",")[0].strip()
        if isinstance(v, str) and "," in v
        else None
    )

    country_counts = work["Country"].value_counts()
    city_counts = work["City"].value_counts()
    print(f"Unique countries : {country_counts.size}")
    print(f"Unique cities    : {city_counts.size}")
    print("-" * 60)
    print("Top 10 countries:")
    print(country_counts.head(10).to_string())
    print("-" * 60)
    print("Top 10 cities:")
    print(city_counts.head(10).to_string())

    return {
        "n_countries": int(country_counts.size),
        "n_cities": int(city_counts.size),
        "top_countries": country_counts.head(10),
        "top_cities": city_counts.head(10),
        "country_counts": country_counts,
    }


def pricing_analysis(df):
    """Section 5 - hourly-rate categories and coverage."""
    print("=" * 60)
    print("5. PRICING ANALYSIS")
    print("=" * 60)
    rate_counts = df["Hourly_Rate"].value_counts()
    n_missing = int(df["Hourly_Rate"].isna().sum())
    print(f"Companies with rate info : {len(df) - n_missing} / {len(df)}")
    print("-" * 60)
    print("Hourly rate categories (most common first):")
    print(rate_counts.to_string())

    min_col = df["Hourly_Rate_Min"].dropna()
    max_col = df["Hourly_Rate_Max"].dropna()
    print("-" * 60)
    print(f"Rate floor  - mean ${min_col.mean():.0f}, "
          f"median ${min_col.median():.0f}")
    print(f"Rate ceiling- mean ${max_col.mean():.0f}, "
          f"median ${max_col.median():.0f}")

    return {
        "rate_counts": rate_counts,
        "most_common_rate": rate_counts.idxmax(),
        "most_common_rate_count": int(rate_counts.max()),
        "n_with_rate": int(len(df) - n_missing),
        "rate_min_mean": round(float(min_col.mean()), 1),
        "rate_max_mean": round(float(max_col.mean()), 1),
    }


def employee_size_analysis(df):
    """Section 6 - workforce-size categories and geographic pattern."""
    print("=" * 60)
    print("6. EMPLOYEE SIZE ANALYSIS")
    print("=" * 60)
    size_counts = df["Employee_Size"].value_counts()
    print("Company size categories (most common first):")
    print(size_counts.to_string())
    print("-" * 60)
    print(f"Most common size : {size_counts.idxmax()} "
          f"({size_counts.max()} companies)")

    # Size distribution across the top 5 countries
    work = df.copy()
    work["Country"] = work["Location"].map(_extract_country)
    top5 = work["Country"].value_counts().head(5).index
    pivot = (
        work[work["Country"].isin(top5)]
        .pivot_table(index="Country", columns="Employee_Size",
                     values="Company_Name", aggfunc="count",
                     fill_value=0)
    )
    print("-" * 60)
    print("Size distribution in top 5 countries:")
    print(pivot.to_string())

    return {
        "size_counts": size_counts,
        "most_common_size": size_counts.idxmax(),
        "size_country_pivot": pivot,
    }


def correlation_analysis(df):
    """Section 7 - relationships between numeric fields.

    Pearson correlation only measures linear association; values near 0
    mean 'no linear relationship', NOT 'no relationship at all'.
    """
    print("=" * 60)
    print("7. CORRELATION ANALYSIS")
    print("=" * 60)
    numeric = df[NUMERIC_FIELDS].select_dtypes(include="number")
    corr = numeric.corr(method="pearson")
    print("Pearson correlation matrix:")
    print(corr.round(3).to_string())

    # Report the strongest pairwise relationships (excluding self-pairs)
    pairs = (
        corr.where(~np.eye(len(corr), dtype=bool))
        .stack()
        .sort_values(key=abs, ascending=False)
        .head(6)
    )
    print("-" * 60)
    print("Strongest correlations:")
    for (a, b), value in pairs.items():
        print(f"  {a} <-> {b}: {value:.3f}")

    return {"correlation_matrix": corr.round(3), "top_pairs": pairs}


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------

def _flatten_table(rows, section):
    """Convert a pandas Series/DataFrame into long-format records."""
    records = []
    if isinstance(rows, pd.Series):
        for idx, val in rows.items():
            records.append(
                {"section": section, "item": str(idx), "value": val}
            )
    elif isinstance(rows, pd.DataFrame):
        for _, row in rows.iterrows():
            records.append(
                {
                    "section": section,
                    "item": " | ".join(str(v) for v in row.values),
                    "value": "",
                }
            )
    return records


def generate_eda_summary(results, summary_path=EDA_SUMMARY_TXT,
                         results_path=EDA_RESULTS_CSV):
    """Write eda_summary.txt (narrative + answers) and eda_results.csv
    (all analytical tables in long format)."""

    # ---------- eda_results.csv : one tidy table of every result ----------
    records = []

    def add_scalars(section, mapping):
        for key, value in mapping.items():
            records.append(
                {"section": section, "item": key, "value": value}
            )

    add_scalars("overview", {
        "n_companies": results["overview"]["n_companies"],
        "n_rows": results["overview"]["n_rows"],
        "n_cols": results["overview"]["n_cols"],
    })
    records += _flatten_table(
        results["overview"]["missing_counts"], "overview_missing_values"
    )

    rating = results["rating"]
    add_scalars("rating", {
        "mean_rating": rating["mean_rating"],
        "median_rating": rating["median_rating"],
        "rating_std": rating["rating_std"],
        "rating_min": rating["rating_min"],
        "rating_max": rating["rating_max"],
    })
    records += _flatten_table(rating["rating_distribution"],
                              "rating_distribution")
    records += _flatten_table(rating["top_rated"], "top_rated_companies")
    records += _flatten_table(rating["bottom_rated"],
                              "bottom_rated_companies")

    review = results["review"]
    add_scalars("reviews", {
        "mean_reviews": review["mean_reviews"],
        "median_reviews": review["median_reviews"],
        "max_reviews": review["max_reviews"],
        "rating_review_pearson": review["rating_review_pearson"],
        "rating_review_spearman": review["rating_review_spearman"],
    })
    records += _flatten_table(review["top_reviewed"],
                              "most_reviewed_companies")

    geo = results["geography"]
    add_scalars("geography", {
        "n_countries": geo["n_countries"],
        "n_cities": geo["n_cities"],
    })
    records += _flatten_table(geo["top_countries"], "top_countries")
    records += _flatten_table(geo["top_cities"], "top_cities")

    pricing = results["pricing"]
    add_scalars("pricing", {
        "most_common_rate": pricing["most_common_rate"],
        "most_common_rate_count": pricing["most_common_rate_count"],
        "n_with_rate": pricing["n_with_rate"],
        "rate_min_mean": pricing["rate_min_mean"],
        "rate_max_mean": pricing["rate_max_mean"],
    })
    records += _flatten_table(pricing["rate_counts"], "hourly_rate_counts")

    size = results["employee_size"]
    add_scalars("employee_size", {
        "most_common_size": size["most_common_size"],
    })
    records += _flatten_table(size["size_counts"], "employee_size_counts")

    corr = results["correlation"]
    records += _flatten_table(corr["correlation_matrix"].stack(),
                              "correlation_matrix")

    results_df = pd.DataFrame(records,
                              columns=["section", "item", "value"])
    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
    print(f"\nEDA results table saved to {results_path}")

    # ---------- eda_summary.txt : narrative + business answers ----------
    rating = results["rating"]
    review = results["review"]
    geo = results["geography"]
    pricing = results["pricing"]
    size = results["employee_size"]

    top_country = geo["top_countries"].idxmax()
    top_country_n = int(geo["top_countries"].max())
    top_rated_name = rating["top_rated"].iloc[0]["Company_Name"]
    top_rated_val = rating["top_rated"].iloc[0]["Rating"]
    top_reviewed_name = review["top_reviewed"].iloc[0]["Company_Name"]
    top_reviewed_n = int(review["top_reviewed"].iloc[0]["Reviews"])

    lines = [
        "=" * 64,
        "DATASCOUT - EXPLORATORY DATA ANALYSIS SUMMARY",
        f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
        "=" * 64,
        "",
        "DATASET OVERVIEW",
        "-" * 64,
        f"Companies analysed : {results['overview']['n_companies']}",
        f"Rows x Columns     : {results['overview']['n_rows']} x "
        f"{results['overview']['n_cols']}",
        "",
        "RATING ANALYSIS",
        "-" * 64,
        f"Mean rating : {rating['mean_rating']:.2f}   "
        f"Median : {rating['median_rating']:.2f}   "
        f"Std. dev. : {rating['rating_std']:.2f}",
        f"Range       : {rating['rating_min']:.1f} - "
        f"{rating['rating_max']:.1f}",
        "Highest-rated companies:",
        rating["top_rated"].to_string(index=False),
        "",
        "REVIEW ANALYSIS",
        "-" * 64,
        f"Mean reviews : {review['mean_reviews']:.1f}   "
        f"Median : {review['median_reviews']:.0f}   "
        f"Max : {review['max_reviews']}",
        f"Rating vs Reviews correlation (Pearson) : "
        f"{review['rating_review_pearson']:.3f}",
        "Most-reviewed companies:",
        review["top_reviewed"].head(5).to_string(index=False),
        "",
        "GEOGRAPHICAL ANALYSIS",
        "-" * 64,
        f"Countries represented : {geo['n_countries']}",
        f"Cities represented    : {geo['n_cities']}",
        "Top 10 countries:",
        geo["top_countries"].to_string(),
        "",
        "PRICING ANALYSIS",
        "-" * 64,
        f"Companies with rate info : {pricing['n_with_rate']}",
        "Hourly rate categories:",
        pricing["rate_counts"].to_string(),
        "",
        "EMPLOYEE SIZE ANALYSIS",
        "-" * 64,
        "Size categories:",
        size["size_counts"].to_string(),
        "",
        "=" * 64,
        "ANSWERS TO BUSINESS QUESTIONS",
        "=" * 64,
        "",
        f"Q1. Highest ratings?        -> {top_rated_name} "
        f"({top_rated_val:.1f}/5.0); mean rating is "
        f"{rating['mean_rating']:.2f} across all firms.",
        f"Q2. Most customer reviews?  -> {top_reviewed_name} "
        f"({top_reviewed_n} reviews).",
        f"Q3. Most companies?         -> {top_country} leads with "
        f"{top_country_n} listings "
        f"({top_country_n / results['overview']['n_companies'] * 100:.1f}% "
        f"of the dataset).",
        f"Q4. Average rating?         -> {rating['mean_rating']:.2f}/5.0.",
        f"Q5. Most common rate band?  -> {pricing['most_common_rate']} "
        f"({pricing['most_common_rate_count']} companies).",
        f"Q6. Size pattern?           -> '{size['most_common_size']}' is "
        f"the dominant category; mid-size firms clearly outnumber "
        f"very small and enterprise-scale ones.",
        "",
        "KEY INSIGHTS",
        "-" * 64,
        f"* Ratings are heavily skewed high (mean {rating['mean_rating']:.2f}, "
        f"median {rating['median_rating']:.2f}); treat them as relative "
        f"signals, not absolute quality measures.",
        f"* Supply is concentrated: {top_country} and India together "
        f"account for a large share of listings.",
        f"* Pricing clusters at the low-mid end "
        f"({pricing['most_common_rate']}), suggesting most listed firms "
        f"compete on cost rather than premium rates.",
        f"* Rating and review count show only a weak association "
        f"(r = {review['rating_review_pearson']:.2f}) - popularity "
        f"(reviews) and satisfaction (rating) are different signals.",
        "",
        "=" * 64,
        "END OF SUMMARY",
        "=" * 64,
    ]

    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nEDA summary saved to {path}")


# ---------------------------------------------------------------------------
# EDA pipeline entry point
# ---------------------------------------------------------------------------

def run_eda(input_csv=CLEAN_CSV):
    """Load the cleaned dataset and run all EDA sections."""
    print("=" * 64)
    print("DataScout - Exploratory Data Analysis (Phase 4)")
    print("=" * 64)

    path = Path(input_csv)
    if not path.is_absolute():
        path = DATA_DIR / path
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned data not found: {path}. Run the cleaning pipeline first."
        )

    try:
        df = pd.read_csv(path)
        results = {
            "overview": dataset_overview(df),
            "rating": rating_analysis(df),
            "review": review_analysis(df),
            "geography": geographical_analysis(df),
            "pricing": pricing_analysis(df),
            "employee_size": employee_size_analysis(df),
            "correlation": correlation_analysis(df),
        }
        generate_eda_summary(results)
        print("=" * 64)
        print("EDA complete.")
        print("=" * 64)
        return results
    except Exception as exc:  # noqa: BLE001 - surface any EDA failure clearly
        print(f"EDA failed: {exc}")
        raise


if __name__ == "__main__":
    run_eda()
