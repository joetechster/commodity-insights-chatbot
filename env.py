from pathlib import Path
from typing import Optional, Set

from dotenv import load_dotenv

_LOADED_DOTENV_PATHS: Set[Path] = set()


def load_env(dotenv_path: Optional[str] = None) -> None:
    path = Path(dotenv_path) if dotenv_path else Path(__file__).resolve().parent / ".env"
    resolved_path = path.resolve()
    if resolved_path in _LOADED_DOTENV_PATHS:
        return
    load_dotenv(dotenv_path=resolved_path, override=False)
    _LOADED_DOTENV_PATHS.add(resolved_path)
