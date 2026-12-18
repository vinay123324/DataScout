"""DataScout - Data Analytics Firm Discovery & Analysis Platform.

Entry point for the project. Currently verifies that the virtual
environment and all required dependencies are installed correctly.
"""

import sys


def check_environment():
    """Verify the Python version and installed package versions."""
    print("=" * 60)
    print("DataScout - Environment Check")
    print("=" * 60)
    print(f"Python version : {sys.version.split()[0]}")
    print(f"Python path    : {sys.executable}")
    print("-" * 60)

    # (package_name, import_name) pairs for dependency verification
    packages = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("requests", "requests"),
        ("beautifulsoup4", "bs4"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
    ]

    for display_name, import_name in packages:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "unknown")
            print(f"{display_name:<15}: {version}")
        except ImportError:
            print(f"{display_name:<15}: NOT INSTALLED")
            return False

    print("=" * 60)
    print("All dependencies verified successfully.")
    return True


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
