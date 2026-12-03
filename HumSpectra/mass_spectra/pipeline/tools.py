"""Поиск внешних программ (msconvert/ProteoWizard) и внятные ошибки.

Порядок поиска msconvert:
    1. явный аргумент (API, ``--msconvert``, поле в web-интерфейсе);
    2. переменная окружения ``HUMSPECTRA_MSCONVERT``;
    3. сохранённая настройка (см. ``settings.py``);
    4. ``PATH``;
    5. стандартные каталоги ProteoWizard: Program Files, Program Files (x86),
       ``%LOCALAPPDATA%\\ProteoWizard``, ``%LOCALAPPDATA%\\Programs`` и per-user
       ClickOnce-установка ``%LOCALAPPDATA%\\Apps\\ProteoWizard*``.

Явно заданный путь не подменяется автопоиском: если он не существует, выбрасывается
``MsconvertNotFound`` — иначе опечатка в настройке молча обрабатывалась бы другой копией.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import settings

MSCONVERT_ENV = "HUMSPECTRA_MSCONVERT"
MSCONVERT_URL = "https://www.proteowizard.org/download.html"

_RELEASE_RE = re.compile(r"ProteoWizard release:\s*([0-9][0-9A-Za-z.\-]*)")
_VERSION_CACHE: Dict[str, Optional[str]] = {}


class MsconvertNotFound(RuntimeError):
    """msconvert не найден; сообщение перечисляет проверенные места и способы задать путь."""

    def __init__(self, checked: Iterable[str] = (), hint: Optional[str] = None):
        self.checked = [str(x) for x in checked]
        self.hint = hint
        lines: List[str] = ["msconvert (ProteoWizard) не найден."]
        if hint:
            lines.append(hint)
        if self.checked:
            lines.append("Проверено:")
            lines.extend(f"  - {item}" for item in self.checked)
        lines.extend([
            "Как задать путь (любой вариант):",
            '  1) humspectra-ms doctor --set-msconvert "<путь>\\msconvert.exe"',
            f"  2) переменная окружения {MSCONVERT_ENV}",
            "  3) добавить каталог ProteoWizard в PATH",
            f"Установка ProteoWizard: {MSCONVERT_URL}",
        ])
        super().__init__("\n".join(lines))


def _exe_names() -> Tuple[str, ...]:
    return ("msconvert.exe", "msconvert") if os.name == "nt" else ("msconvert",)


def _is_bare(value: str) -> bool:
    """Имя программы без каталога (``msconvert``), а не путь."""
    path = Path(value)
    return path.name == value and not path.is_absolute()


def _as_file(value: object) -> Optional[Path]:
    """Существующий файл по пути/имени программы или None."""
    raw = os.path.expandvars(os.path.expanduser(str(value).strip().strip('"').strip("'")))
    if not raw:
        return None
    path = Path(raw)
    if path.is_file():
        return path.resolve()
    if _is_bare(raw):
        found = shutil.which(raw)
        if found:
            return Path(found).resolve()
    return None


def _dedupe(paths: Iterable[Path]) -> List[Path]:
    return list(dict.fromkeys(Path(p) for p in paths))


def _standard_candidates() -> List[Path]:
    """Стандартные каталоги установки ProteoWizard (Windows)."""
    if os.name != "nt":
        return []
    roots = [
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramW6432"),
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("LOCALAPPDATA"),
    ]
    patterns = (
        "ProteoWizard/msconvert.exe",
        "ProteoWizard*/msconvert.exe",
        "ProteoWizard/ProteoWizard */msconvert.exe",
        "ProteoWizard/*/msconvert.exe",
        "ProteoWizard*/*/msconvert.exe",
        "Programs/ProteoWizard/msconvert.exe",
        "Programs/ProteoWizard*/msconvert.exe",
        "Programs/ProteoWizard/*/msconvert.exe",
        "Programs/ProteoWizard*/*/msconvert.exe",
        "Apps/ProteoWizard*/msconvert.exe",
        "Apps/ProteoWizard*/*/msconvert.exe",
    )
    found: List[Path] = []
    for root in roots:
        if not root:
            continue
        for pattern in patterns:
            found.extend(Path(p) for p in glob.glob(os.path.join(root, pattern)))
    return _dedupe(found)


def _python_candidates() -> List[Path]:
    """msconvert рядом с текущим Python/в conda-окружении."""
    base = Path(sys.executable).resolve().parent
    out: List[Path] = []
    for name in _exe_names():
        out.append(base / name)
        if os.name == "nt":
            out.append(base / "Scripts" / name)
            out.append(base.parent / "Library" / "bin" / name)
    return _dedupe(out)


def _checked_locations(stale: Iterable[str] = ()) -> List[str]:
    """Короткий список мест, где искали — попадает в текст ошибки."""
    out = list(stale)
    env = os.environ.get(MSCONVERT_ENV)
    if env:
        out.append(f"{MSCONVERT_ENV}={env!r} — файл не найден")
    saved = settings.get_msconvert()
    if saved:
        out.append(f"настройка msconvert={saved!r} — файл не найден")
    else:
        out.append(f"настройка msconvert: не задана ({settings.settings_path()})")
    out.append("PATH: msconvert")
    if os.name == "nt":
        for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(root)
            if base:
                out.append(os.path.join(base, "ProteoWizard", "...", "msconvert.exe"))
        local = os.environ.get("LOCALAPPDATA")
        if local:
            out.append(os.path.join(local, "Apps", "ProteoWizard*", "msconvert.exe"))
    out.append(f"рядом с Python: {Path(sys.executable).resolve().parent}")
    return list(dict.fromkeys(out))


def _resolve(explicit: Optional[str] = None) -> Tuple[Path, str]:
    """Вернуть (путь, источник); источник — explicit/env/settings/PATH/known-dirs."""
    if explicit:
        path = _as_file(explicit)
        if path is None:
            raw = os.path.expandvars(os.path.expanduser(str(explicit)))
            raise MsconvertNotFound(
                [f"явно заданный путь: {raw!r} — файл не найден"],
                hint="Заданный путь не существует или не является файлом.",
            )
        return path, "explicit"

    stale: List[str] = []
    env = os.environ.get(MSCONVERT_ENV, "").strip()
    if env:
        path = _as_file(env)
        if path is not None:
            return path, "env"
        stale.append(f"{MSCONVERT_ENV}={env!r} — файл не найден")

    saved = settings.get_msconvert()
    if saved:
        path = _as_file(saved)
        if path is not None:
            return path, "settings"
        stale.append(f"настройка msconvert={saved!r} — файл не найден")

    found = shutil.which("msconvert")
    if found:
        return Path(found).resolve(), "PATH"

    for path in _standard_candidates() + _python_candidates():
        if path.is_file():
            return path.resolve(), "known-dirs"

    raise MsconvertNotFound(_checked_locations(stale))


def resolve_msconvert(explicit: Optional[str] = None) -> Path:
    """Найти msconvert: явный путь → env → настройки → PATH → стандартные каталоги."""
    return _resolve(explicit)[0]


def parse_msconvert_version(text: str) -> Optional[str]:
    """Версия из вывода ``msconvert --help`` (``ProteoWizard release: 3.0.21229 (9668f52)``)."""
    match = _RELEASE_RE.search(text or "")
    return match.group(1) if match else None


def msconvert_version(path: object, timeout: float = 20.0) -> Optional[str]:
    """Версия ProteoWizard для файла msconvert; None, если запустить не удалось."""
    exe = Path(path)
    key = str(exe.resolve()) if exe.exists() else str(exe)
    if key in _VERSION_CACHE:
        return _VERSION_CACHE[key]
    version: Optional[str] = None
    if exe.is_file():
        try:
            res = subprocess.run([str(exe), "--help"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=timeout)
            version = parse_msconvert_version(f"{res.stdout}\n{res.stderr}")
        except (OSError, subprocess.SubprocessError):
            version = None
    _VERSION_CACHE[key] = version
    return version


def clear_cache() -> None:
    """Сбросить кэш версий (после смены настроек в тестах)."""
    _VERSION_CACHE.clear()


def describe_msconvert(explicit: Optional[str] = None) -> Dict[str, Any]:
    """Статус msconvert для web/CLI: найден ли, путь, версия, источник."""
    try:
        path, source = _resolve(explicit)
    except MsconvertNotFound as exc:
        return {"found": False, "path": None, "version": None, "source": None,
                "checked": exc.checked, "error": str(exc)}
    return {"found": True, "path": str(path), "version": msconvert_version(path),
            "source": source, "checked": [], "error": None}
