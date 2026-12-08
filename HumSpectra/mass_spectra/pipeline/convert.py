"""
Конвертация файлов прибора (Bruker .d, Thermo .raw) в профильный mzML программой msconvert (ProteoWizard).

Спектр остаётся профильным (без peakPicking): пики выделяет pipeline.peaks.pick_peaks.
Лишние нулевые точки удаляются фильтром zeroSamples removeExtra — так конвертированы данные серии
monitoring (msconvert 3.0.21229). msconvert можно запускать и через обёртку (Docker + Wine), путь передаётся в exe.

Если exe не задан, программа ищется автоматически (см. pipeline.tools.resolve_msconvert):
явный путь → HUMSPECTRA_MSCONVERT → настройки → PATH → стандартные каталоги ProteoWizard.
"""
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from .tools import MsconvertNotFound, resolve_msconvert

RAW_SUFFIXES = (".d", ".raw", ".wiff", ".baf")


def msconvert_args(src, out_dir, ms_levels: str = "1-", extra_filters: Sequence[str] = ()) -> List[str]:
    """Аргументы msconvert после имени программы: профильный mzML, zlib, zeroSamples removeExtra."""
    args = [str(src), "-o", str(out_dir), "--mzML", "--zlib", "--filter", f"msLevel {ms_levels}",
            "--filter", f"zeroSamples removeExtra {ms_levels}"]
    for f in extra_filters:
        args += ["--filter", f]
    return args


def convert_to_mzml(src, out_dir, exe: Optional[str] = None, overwrite: bool = False,
                    timeout: Optional[float] = 1800, **kwargs) -> Path:
    """
    Конвертирует один файл прибора в out_dir/<имя>.mzML; уже существующий результат не пересчитывается.

    exe=None — автопоиск msconvert; если путь задан явно, он должен существовать.

    Return
    ------
    Path к mzML
    """
    src, out_dir = Path(src), Path(out_dir)
    out = out_dir / (src.stem + ".mzML")
    if out.exists() and not overwrite:
        return out
    exe_path = resolve_msconvert(exe)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run([str(exe_path)] + msconvert_args(src, out_dir, **kwargs),
                             capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        raise MsconvertNotFound(
            [f"не удалось запустить {exe_path}: {exc}"],
            hint="Файл msconvert найден, но не запускается.") from exc
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"msconvert ({res.returncode}) не создал {out}:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
    return out


def find_inputs(root, skip_dirs=("SN_",), include_tables: bool = False) -> List[Path]:
    """
    Все спектры в папке и подпапках: файлы прибора (.d — это папка) и .mzML. Папки, начинающиеся с skip_dirs
    (результаты apply_snr и т.п.), пропускаются; .mzML с тем же именем, что и файл прибора, считается его конвертацией.

    include_tables=True добавляет табличные спектры (csv/txt/tsv/xlsx/xls, см.
    ``pipeline.tables``) — для уже извлечённых пик-листов; по умолчанию выключено,
    чтобы ``run_batch`` классического mzML-пайплайна не получал CSV.
    """
    from .tables import TABLE_SUFFIXES

    root = Path(root)
    suffixes = set(RAW_SUFFIXES) | {".mzml"}
    if include_tables:
        suffixes |= set(TABLE_SUFFIXES)
    found = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).parts
        if any(part.startswith(skip_dirs) for part in rel[:-1]) or any(part.lower().endswith(".d") for part in rel[:-1]):
            continue
        if p.suffix.lower() in suffixes:
            found.setdefault(str(p.parent / p.stem), []).append(p)
    out = []
    for key, paths in found.items():
        mz = [p for p in paths if p.suffix.lower() == ".mzml"]
        out.append(mz[0] if mz else paths[0])
    return out
