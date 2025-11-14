from pathlib import Path
import os

from dotenv import load_dotenv

# Directory containing this file: .../project/src
SRC_DIR = Path(__file__).resolve().parent

# Project root: .../project
BASE_DIR = SRC_DIR.parent 

# Load .env from the same folder as this file, if present
_env_path = SRC_DIR / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path)

# Directories (now absolute paths under the project root)
DATA_DIR = str(BASE_DIR / "data")
RESULTS_DIR = str(BASE_DIR / "results")

# Approximate NBA salary cap for 2024-25 (used for salary_pct_cap)
NBA_SALARY_CAP = float(os.getenv("NBA_SALARY_CAP", "141000000"))

# Balldontlie configuration
BALLDONTLIE_SEASON = int(os.getenv("BALLDONTLIE_SEASON", "2024"))
BALLDONTLIE_BASE_URL = os.getenv("BALLDONTLIE_BASE_URL", "https://api.balldontlie.io/v1")
BALLDONTLIE_API_KEY = os.getenv("BALLDONTLIE_API_KEY", "")
