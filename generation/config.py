"""Shared configuration for the generation package.

Single source of truth for the Gemini API key env var name and path
constants, so no script has to guess a cwd-relative path or hardcode an
absolute one.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
# "-latest" alias rather than a pinned version: Google periodically retires
# specific dated models for new API keys (e.g. gemini-2.5-flash 404s for new
# keys as of this writing) while keeping the "-latest" alias pointed at
# whatever the current recommended flash-tier model is.
MODEL_NAME = "gemini-flash-latest"

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = REPO_ROOT / "dataset" / "emails.json"
GENERATED_REPLIES_PATH = REPO_ROOT / "generation" / "generated" / "generated_replies.json"
RESULTS_DIR = REPO_ROOT / "results"

REQUESTS_PER_MINUTE = 8
SECONDS_PER_REQUEST = 60 / REQUESTS_PER_MINUTE + 0.5
MAX_RETRIES = 5


def default_api_key() -> str | None:
    return os.getenv(GEMINI_API_KEY_ENV)
