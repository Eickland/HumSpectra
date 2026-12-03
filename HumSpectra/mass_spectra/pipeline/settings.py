"""Пользовательские настройки HumSpectra (путь к msconvert и т.п.).

Файл лежит в профиле пользователя, а не в репозитории:
    Windows   %APPDATA%\\HumSpectra\\settings.json
    Linux     $XDG_CONFIG_HOME/humspectra/settings.json (по умолчанию ~/.config/humspectra)
    macOS     ~/Library/Application Support/HumSpectra/settings.json

Переменная HUMSPECTRA_SETTINGS переопределяет путь к файлу — это удобно для тестов
и для переносимых сборок.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

APP_NAME = "HumSpectra"
SETTINGS_ENV = "HUMSPECTRA_SETTINGS"


def settings_path() -> Path:
    """Путь к settings.json с учётом платформы и HUMSPECTRA_SETTINGS."""
    override = os.environ.get(SETTINGS_ENV)
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME / "settings.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME / "settings.json"
    base = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return Path(base) / APP_NAME.lower() / "settings.json"


def load_settings() -> Dict[str, Any]:
    """Прочитать настройки; отсутствующий или битый файл — пустой словарь."""
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(**values: Any) -> Path:
    """Обновить настройки (None удаляет ключ) и атомарно записать файл."""
    path = settings_path()
    data = load_settings()
    for key, value in values.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def get_msconvert() -> Optional[str]:
    """Сохранённый путь к msconvert или None."""
    value = load_settings().get("msconvert")
    return value if isinstance(value, str) and value.strip() else None


def set_msconvert(path: Optional[str]) -> Path:
    """Сохранить (или сбросить, если None) путь к msconvert."""
    return save_settings(msconvert=str(path) if path else None)
