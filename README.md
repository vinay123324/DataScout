# DataScout – Data Analytics Firm Discovery & Analysis Platform

A Python project that discovers, collects, analyzes, and visualizes data
analytics firms from public web sources.

## Project Structure

```
dataSCOUT/
├── venv/                  # Python virtual environment (not committed)
├── data/                  # Raw and processed datasets (CSV/JSON)
├── scraper/
│   ├── __init__.py
│   └── scraper.py         # Web scraping logic (requests + BeautifulSoup)
├── analysis/
│   ├── __init__.py
│   └── analysis.py        # Data cleaning and analysis (pandas)
├── visualizations/        # Generated charts and figures
├── main.py                # Project entry point / environment check
├── requirements.txt       # Pinned Python dependencies
└── README.md
```

## Tech Stack

- **Python 3.13**
- **pandas / numpy** – data manipulation and statistics
- **requests / beautifulsoup4** – web scraping
- **matplotlib / seaborn** – data visualization
- **VS Code** – editor

## Setup (Windows)

Run these commands from the project root in a terminal:

```bash
# 1. Create the virtual environment (an isolated Python install)
python -m venv venv

# 2. Activate it
#    Git Bash / CMD:
venv\Scripts\activate
#    PowerShell:
#    .\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify everything works
python main.py
```

To deactivate the environment later, run `deactivate`.

## Usage

```bash
python main.py            # Environment / dependency check
python -m scraper.scraper # (Phase 2) run the scraper
python -m analysis.analysis  # (Phase 3) run the analysis
```

## Development Phases

1. **Phase 1** – Project setup (this phase)
2. **Phase 2** – Web scraping implementation
3. **Phase 3** – Data analysis implementation
4. **Phase 4** – Visualizations and reporting

## Notes

- All paths in the code are resolved relative to the project root, so
  scripts work no matter which directory you run them from.
- Keep the virtual environment (`venv/`) out of version control.
