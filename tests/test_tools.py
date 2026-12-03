"""Автопоиск msconvert и пользовательские настройки (без реального запуска msconvert)."""
import json
import os
from pathlib import Path

import pytest

from HumSpectra.mass_spectra.pipeline import settings, tools
from HumSpectra.mass_spectra.pipeline.convert import convert_to_mzml


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Изолировать настройки, PATH и стандартные каталоги от машины разработчика."""
    monkeypatch.setenv(settings.SETTINGS_ENV, str(tmp_path / "settings.json"))
    monkeypatch.delenv(tools.MSCONVERT_ENV, raising=False)
    empty = tmp_path / "empty"
    for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(empty))
    monkeypatch.setattr(tools, "_python_candidates", lambda: [])
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    tools.clear_cache()
    yield
    tools.clear_cache()


def make_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stub", encoding="utf-8")
    return path


def test_settings_roundtrip(tmp_path):
    assert settings.get_msconvert() is None
    saved = settings.set_msconvert("C:/tools/msconvert.exe")
    assert saved == tmp_path / "settings.json"
    assert settings.get_msconvert() == "C:/tools/msconvert.exe"
    assert json.loads(saved.read_text(encoding="utf-8"))["msconvert"] == "C:/tools/msconvert.exe"
    settings.set_msconvert(None)
    assert settings.get_msconvert() is None
    assert json.loads(saved.read_text(encoding="utf-8")) == {}


def test_settings_tolerates_broken_file():
    settings.settings_path().parent.mkdir(parents=True, exist_ok=True)
    settings.settings_path().write_text("{broken", encoding="utf-8")
    assert settings.load_settings() == {}
    settings.set_msconvert("x")
    assert settings.load_settings()["msconvert"] == "x"


def test_explicit_path_wins_and_must_exist(tmp_path):
    exe = make_exe(tmp_path / "bin" / "msconvert.exe")
    assert tools.resolve_msconvert(str(exe)) == exe.resolve()
    assert tools.describe_msconvert(str(exe))["source"] == "explicit"

    with pytest.raises(tools.MsconvertNotFound) as excinfo:
        tools.resolve_msconvert(str(tmp_path / "nope" / "msconvert.exe"))
    message = str(excinfo.value)
    assert "не найден" in message and "doctor --set-msconvert" in message


def test_resolution_order_env_settings_path_known_dirs(tmp_path, monkeypatch):
    env_exe = make_exe(tmp_path / "env" / "msconvert.exe")
    set_exe = make_exe(tmp_path / "settings" / "msconvert.exe")
    path_exe = make_exe(tmp_path / "path" / "msconvert.exe")
    known_exe = make_exe(tmp_path / "known" / "msconvert.exe")

    monkeypatch.setenv(tools.MSCONVERT_ENV, str(env_exe))
    settings.set_msconvert(str(set_exe))
    assert tools.resolve_msconvert() == env_exe.resolve()

    monkeypatch.delenv(tools.MSCONVERT_ENV)
    assert tools.resolve_msconvert() == set_exe.resolve()

    settings.set_msconvert(None)
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(path_exe))
    assert tools.resolve_msconvert() == path_exe.resolve()

    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setattr(tools, "_standard_candidates", lambda: [known_exe])
    assert tools.resolve_msconvert() == known_exe.resolve()


def test_stale_setting_does_not_block_path(tmp_path, monkeypatch):
    path_exe = make_exe(tmp_path / "path" / "msconvert.exe")
    settings.set_msconvert(str(tmp_path / "gone" / "msconvert.exe"))
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(path_exe))
    assert tools.resolve_msconvert() == path_exe.resolve()


@pytest.mark.skipif(os.name != "nt", reason="ClickOnce-установка только на Windows")
def test_clickonce_apps_candidate(tmp_path, monkeypatch):
    local = tmp_path / "local"
    exe = make_exe(local / "Apps" / "ProteoWizard 3.0.21229.abc 64-bit" / "msconvert.exe")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    info = tools.describe_msconvert()
    assert info["found"] and Path(info["path"]) == exe.resolve()
    assert info["source"] == "known-dirs"


def test_missing_error_lists_places_and_fixes(tmp_path):
    with pytest.raises(tools.MsconvertNotFound) as excinfo:
        tools.resolve_msconvert()
    message = str(excinfo.value)
    assert "Проверено:" in message
    assert str(tmp_path / "settings.json") in message
    assert tools.MSCONVERT_ENV in message
    assert "doctor --set-msconvert" in message
    assert "proteowizard.org" in message.lower()


def test_version_parser():
    assert tools.parse_msconvert_version(
        "msconvert\nProteoWizard release: 3.0.21229 (9668f52)\n") == "3.0.21229"
    assert tools.parse_msconvert_version("no version here") is None


def test_version_runs_help(tmp_path, monkeypatch):
    exe = make_exe(tmp_path / "msconvert.exe")

    class Result:
        stdout = "ProteoWizard release: 3.0.999"
        stderr = ""

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Result()

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    assert tools.msconvert_version(exe) == "3.0.999"
    assert calls == [[str(exe), "--help"]]


def test_convert_reports_missing_msconvert(tmp_path):
    src = tmp_path / "sample.d"
    src.mkdir()
    with pytest.raises(tools.MsconvertNotFound):
        convert_to_mzml(src, tmp_path / "out")
