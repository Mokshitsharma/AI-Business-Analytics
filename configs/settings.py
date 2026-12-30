# configs/settings.py

import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
JWT_SECRET = os.getenv("JWT_SECRET", "")

DATA_DIR = os.getenv("DATA_DIR", "data/")
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", "data/outputs/")
JOBS_DB = os.getenv("JOBS_DB", "data/jobs.db")
UPLOADS_DIR = os.getenv("UPLOADS_DIR", "data/uploads/")
