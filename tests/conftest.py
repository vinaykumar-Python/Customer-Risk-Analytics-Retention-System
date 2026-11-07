import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("APP_SECRET_KEY", "pytest-only-secret-key-not-for-deployments")
os.environ.setdefault("ADMIN_USERNAME", "pytest-admin")
os.environ.setdefault("ADMIN_PASSWORD", "pytest-only-password")

from app import db

with patch.object(db, "ensure_database"), patch.object(db, "register_model_version"):
    import webapp
