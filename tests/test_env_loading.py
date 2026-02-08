import importlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import env


def test_load_env_injects_values(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("TEST_ENV_LOADER_VALUE=from_dotenv\n", encoding="utf-8")
    monkeypatch.delenv("TEST_ENV_LOADER_VALUE", raising=False)

    env_module = importlib.reload(env)
    env_module.load_env(str(dotenv_path))

    assert os.getenv("TEST_ENV_LOADER_VALUE") == "from_dotenv"


def test_load_env_preserves_existing_environment(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("TEST_ENV_KEEP=shell_value\n", encoding="utf-8")
    monkeypatch.setenv("TEST_ENV_KEEP", "preset_value")

    env_module = importlib.reload(env)
    env_module.load_env(str(dotenv_path))

    assert os.getenv("TEST_ENV_KEEP") == "preset_value"


def test_load_env_missing_file_does_not_fail(tmp_path):
    missing = tmp_path / "does_not_exist.env"
    env_module = importlib.reload(env)
    env_module.load_env(str(missing))
