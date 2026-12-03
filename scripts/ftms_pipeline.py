#!/usr/bin/env python3
"""
Полная обработка серии FT-ICR MS: .d/.raw/.mzML → пики → калибровка → формулы → загрязнения → дескрипторы → статистика.

Примеры
-------
# папка с mzML (или .d — тогда нужен msconvert), бланк, две группы, исключения
python scripts/ftms_pipeline.py D:/lab/MassSpectraNew/Converted_Data/monitoring D:/lab/final_spectra \\
    --blank D:/lab/MassSpectraNew/Converted_Data/monitoring/2026_01_28/MeOH_000001 \\
    --group Baikal=SLB --group "Solzan=SL\\d" --exclude ADOM-SLB-BO-3_000001 ADOM-SLB-B3-2_000001 --jobs 2

# только конвертация и обработка .d через msconvert в Docker/Wine
python scripts/ftms_pipeline.py /data/raw /data/out --msconvert ~/bin/msconvert

Результат: peaks/, formulas/, qc/, all_formulas.csv, summary_descriptors.csv, summary_qc.csv, blank_formulas.csv,
statistics.csv (две группы), statistics_without_poor.csv. Параметры по умолчанию — PipelineParams.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from HumSpectra.mass_spectra.pipeline import PipelineParams, run_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", help="папка со спектрами (.d/.raw/.mzML, поиск во всех подпапках) или файл")
    ap.add_argument("out", help="папка результатов")
    ap.add_argument("--blank", help="бланк растворителя (файл/папка .d или mzML)")
    ap.add_argument("--blank-reference", help="проба для калибровки бланка (имя или путь); по умолчанию — из той же папки")
    ap.add_argument("--group", action="append", default=[], metavar="ИМЯ=REGEX",
                    help="группа проб по регулярному выражению в имени; первое совпадение выигрывает")
    ap.add_argument("--exclude", nargs="*", default=[], help="имена проб, которые не обрабатываются")
    ap.add_argument("--msconvert", default=None,
                    help="путь к msconvert (по умолчанию — автопоиск: PATH, настройки, стандартные каталоги)")
    ap.add_argument("--sn", type=float, default=6.0, help="порог пиков по локальному S/N (по умолчанию 6)")
    ap.add_argument("--tol-min", type=float, default=0.5); ap.add_argument("--tol-max", type=float, default=1.0)
    ap.add_argument("--fatty-acids", type=int, nargs=2, default=(12, 18), metavar=("MIN", "MAX"),
                    help="жирные кислоты-загрязнители CnH2nO2, n включительно")
    ap.add_argument("--no-blank", action="store_true", help="не удалять формулы бланка")
    ap.add_argument("--no-contaminants", action="store_true"); ap.add_argument("--no-polyether", action="store_true")
    ap.add_argument("--no-periodic", action="store_true", help="не искать периодическую ошибку по 1/m")
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    groups = dict(g.split("=", 1) for g in a.group) or None
    p = PipelineParams(sn=a.sn, tol_min=a.tol_min, tol_max=a.tol_max, fatty_acids=tuple(a.fatty_acids),
                       remove_blank=not a.no_blank, remove_contaminants=not a.no_contaminants,
                       remove_polyether=not a.no_polyether, periodic=not a.no_periodic)
    inputs = a.inputs if Path(a.inputs).is_dir() else [a.inputs]
    res = run_batch(inputs, a.out, p, blank=a.blank, blank_reference=a.blank_reference, groups=groups,
                    exclude=a.exclude, msconvert=a.msconvert, jobs=a.jobs, overwrite=a.overwrite)
    Q = res["qc"]
    print(f"Проб: {len(Q)}; качество: {Q['quality'].value_counts().to_dict() if len(Q) else {}}")
    if "statistics" in res:
        S = res["statistics"].sort_values("p")
        print(S.head(15).to_string(index=False))
    print(f"Результаты: {a.out}")


if __name__ == "__main__":
    main()
