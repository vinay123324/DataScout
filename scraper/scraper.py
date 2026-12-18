"""Web scraper for DataScout.

Discovers data-analytics companies listed on GoodFirms, extracts
structured information from each company card, and saves the results
to ``data/companies.csv``.

Target: https://www.goodfirms.co/big-data-analytics/data-analytics

Design notes
------------
* GoodFirms renders company cards server-side, so plain ``requests``
  + ``BeautifulSoup`` is sufficient (no headless browser needed).
* Pagination is URL-based: ``?page=2``, ``?page=3``, ... (~48 cards/page).
* We stop as soon as ``MAX_COMPANIES`` unique records are collected.
* Politeness: a fixed delay between page requests, descriptive User-Agent,
  and standard timeout/retry handling. We only fetch public listing pages.
"""

import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = "https://www.goodfirms.co/big-data-analytics/data-analytics"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_CSV = DATA_DIR / "companies.csv"

MAX_COMPANIES = 150          # stop after collecting this many unique firms
REQUEST_DELAY = 2.0          # seconds to wait between page requests
REQUEST_TIMEOUT = 30         # seconds before a request is considered failed
MAX_RETRIES = 2              # retries per page on transient network errors

CSV_COLUMNS = [
    "Company_Name",
    "Website",
    "Profile_URL",
    "Rating",
    "Reviews",
    "Hourly_Rate",
    "Employee_Size",
    "Founded_Year",
    "Location",
    "Description",
]


def get_headers():
    """Return standard HTTP headers for polite scraping requests."""
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_page(url, session=None):
    """Fetch a page with retries and return its HTML text.

    Args:
        url: Absolute URL to fetch.
        session: Optional ``requests.Session`` for connection reuse.

    Returns:
        The response HTML as a string, or ``None`` if all attempts fail.
    """
    client = session or requests
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.get(
                url,
                headers=get_headers(),
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_error = exc
            print(f"    ! Request failed (attempt {attempt}/{MAX_RETRIES}): {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(REQUEST_DELAY)

    print(f"    ! Giving up on {url}: {last_error}")
    return None


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _clean_text(tag):
    """Return stripped text of a BeautifulSoup tag, or None if absent."""
    if tag is None:
        return None
    text = tag.get_text(" ", strip=True)
    return text or None


def _extract_int(text):
    """Extract the first integer from a string (e.g. '3 Reviews' -> 3)."""
    if not text:
        return None
    match = re.search(r"\d+", text)
    return int(match.group()) if match else None


def _extract_year(text):
    """Extract a 4-digit founded year from text, if present."""
    if not text:
        return None
    match = re.search(r"(19|20)\d{2}", text)
    return int(match.group()) if match else None


def _field_text(card, css_class):
    """Get the <span> text inside a firm info block like .firm-pricing.

    The site renders unavailable values as the literal string 'NA';
    normalize those to None so pandas stores them as missing values.
    """
    block = card.select_one(f".{css_class} span")
    text = _clean_text(block)
    return None if text in (None, "NA", "N/A", "-") else text


def _extract_description(card):
    """Extract the firm description, excluding the 'read more' link text."""
    desc = card.select_one(".firm-short-description")
    if desc is None:
        return None
    # Remove the trailing profile link ("read X reviews & insights")
    for link in desc.find_all("a"):
        link.decompose()
    text = desc.get_text(" ", strip=True)
    # Remove leftover '...' separators at the end
    text = re.sub(r"\s*\.\.\.\s*$", "", text).strip()
    return text or None


def parse_company_card(card, base_url=BASE_URL):
    """Extract a single company's data from a ``li.firm-wrapper`` card.

    Args:
        card: BeautifulSoup tag for one company card.
        base_url: Base URL used to resolve relative profile links.

    Returns:
        dict with keys matching CSV_COLUMNS, or None if the card lacks
        a company name (unusable record).
    """
    # Company name and external website come from the logo link / name link
    logo_link = card.select_one("a.firm-logo")
    name_tag = card.select_one("h3.firm-name a")
    company_name = _clean_text(name_tag)
    if not company_name:
        return None

    # External website: prefer the logo link, fall back to 'Visit Website'.
    # GoodFirms links internally to '/company/<slug>' when a firm has not
    # published an external site - treat that as "no website" (None).
    website = None
    if logo_link and logo_link.get("href"):
        href = logo_link["href"]
        website = None if href.startswith("/") else href.split("?")[0]
    else:
        visit = card.select_one("a.visit-website.web-url")
        if visit and visit.get("href") and not visit["href"].startswith("/"):
            website = visit["href"]

    # Internal profile URL (resolve relative -> absolute, drop #fragment)
    profile_tag = card.select_one("a.visit-profile")
    profile_url = None
    if profile_tag and profile_tag.get("href"):
        profile_url = urljoin(base_url, profile_tag["href"]).split("#")[0]

    rating_tag = card.select_one(".firm-rating .rating-number")
    rating_text = _clean_text(rating_tag)
    try:
        rating = float(rating_text) if rating_text else None
    except ValueError:
        rating = None

    reviews_tag = card.select_one(".firm-rating a.visit-profile")
    reviews = _extract_int(_clean_text(reviews_tag))

    return {
        "Company_Name": company_name,
        "Website": website,
        "Profile_URL": profile_url,
        "Rating": rating,
        "Reviews": reviews,
        "Hourly_Rate": _field_text(card, "firm-pricing"),
        "Employee_Size": _field_text(card, "firm-employees"),
        "Founded_Year": _extract_year(_field_text(card, "firm-founded")),
        "Location": _field_text(card, "firm-location"),
        "Description": _extract_description(card),
    }


# ---------------------------------------------------------------------------
# Scraping pipeline
# ---------------------------------------------------------------------------

def scrape_page(page_num, session=None):
    """Fetch and parse one listing page.

    Args:
        page_num: 1-based page number (page 1 is the base URL).
        session: Optional requests.Session.

    Returns:
        List of company dicts found on the page (possibly empty).
    """
    url = BASE_URL if page_num == 1 else f"{BASE_URL}?page={page_num}"
    print(f"  Fetching page {page_num}: {url}")

    html = fetch_page(url, session=session)
    if html is None:
        return []

    soup = BeautifulSoup(html, "html.parser")
    cards = soup.select("li.firm-wrapper")
    print(f"    Found {len(cards)} company card(s)")

    companies = []
    for card in cards:
        record = parse_company_card(card)
        if record is not None:
            companies.append(record)
    return companies


def _dedupe_key(record):
    """Return a stable key used to detect duplicate companies.

    Prefers the profile URL path (e.g. '/company/itelence'); falls back
    to the normalized company name when no profile link exists.
    """
    if record.get("Profile_URL"):
        return urlparse(record["Profile_URL"]).path.lower()
    return record["Company_Name"].strip().lower()


def scrape_companies(max_companies=MAX_COMPANIES):
    """Scrape listing pages until ``max_companies`` unique firms are found.

    Returns:
        List of unique company dicts.
    """
    collected = []
    seen = set()
    page_num = 1

    with requests.Session() as session:
        while len(collected) < max_companies:
            page_records = scrape_page(page_num, session=session)

            if not page_records:
                print("  No more company cards found - stopping.")
                break

            new_on_page = 0
            for record in page_records:
                key = _dedupe_key(record)
                if key in seen:
                    continue
                seen.add(key)
                collected.append(record)
                new_on_page += 1
                if len(collected) >= max_companies:
                    break

            print(
                f"    +{new_on_page} new | total unique: {len(collected)}"
            )

            if len(collected) >= max_companies:
                break
            page_num += 1
            time.sleep(REQUEST_DELAY)  # polite delay between page requests

    return collected


def save_to_csv(companies, filepath=OUTPUT_CSV):
    """Organize records into a DataFrame and save as CSV.

    Args:
        companies: List of company dicts.
        filepath: Output CSV path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(companies, columns=CSV_COLUMNS)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(df)} records to {filepath}")
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def scrape_firms():
    """Main scraping routine: collect companies and persist to CSV."""
    print("=" * 60)
    print("DataScout Scraper - GoodFirms Data Analytics Companies")
    print("=" * 60)

    companies = scrape_companies()
    df = save_to_csv(companies)

    print("=" * 60)
    print(f"Scraping complete: {len(df)} companies collected.")
    print("=" * 60)
    return df


if __name__ == "__main__":
    scrape_firms()
