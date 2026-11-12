#!/usr/bin/env python3
"""
Единый порог S/N для профильных mzML-спектров.

Для каждого .mzML в папке и во всех её подпапках:
  1. оценивает уровень шума по всем MS1-точкам файла (тот же метод, что в
     percentile_vs_snr.py: «пустые» области дефекта масс, а если их нет —
     все ненулевые точки с σ-клиппингом);
  2. ставит порог интенсивности  I_порог = S/N × медиана_шума;
  3. записывает копию файла, в которой у MS1-спектров оставлены только точки
     с I >= I_порог (спектры других уровней MS не меняются). Порог, шум и S/N
     записываются в метаданные каждого спектра (userParam в mzML).
Исходные файлы не изменяются; структура подпапок в выходной папке сохраняется.

Запуск (в WSL, рядом с percentile_vs_snr.py):
    python3 apply_snr.py ПАПКА_С_MZML --sn 5
    python3 apply_snr.py ПАПКА --sn 5 --out /путь/к/выходу --masslist

Дальше в HumSpectra отфильтрованные файлы читаются без повторного перцентиля:
    mraw.extract_mass_list(path, low_percentile=0)          # порог уже применён
(при low_percentile=0 нижний порог равен минимуму, т.е. остаются все точки).

Если хочется не создавать новые файлы, в summary.csv есть столбец
equivalent_percentile — перцентиль, который на ИСХОДНОМ файле даёт тот же
порог: extract_mass_list(исходный_путь, low_percentile=<это значение>).

Нужны numpy и pyopenms (как в HumSpectra).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from percentile_vs_snr import robust_noise, gap_mask, looks_centroided, count_maxima  # noqa: E402

try:
    from pyopenms import MSExperiment, MzMLFile  # type: ignore
except ImportError:
    sys.exit("Нужен pyopenms (pip install pyopenms)")

SKIP_DIRS = {"percentile_vs_snr"}


def find_mzml(root, out_dir):
    out_dir = out_dir.resolve()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() != ".mzml" or not p.is_file():
            continue
        rp = p.resolve()
        if out_dir == rp.parent or out_dir in rp.parents:
            continue                      # не обрабатываем собственные результаты
        parts = p.relative_to(root).parts[:-1]
        if SKIP_DIRS & set(parts) or any(x.startswith("SN_") for x in parts):
            continue                      # результаты других запусков (SN_5, SN_10 …) — не исходные данные
        yield p


def estimate_noise(all_mz, all_I, a):
    med_g, sig_g, _ = robust_noise(all_I)
    gm = gap_mask(all_mz, a.hc_max, a.oc_min, a.hc_min, a.oc_max, a.margin, a.min_gap)
    med_gap, sig_gap, n_gap = robust_noise(all_I[gm]) if gm.sum() >= 50 else (np.nan, np.nan, 0)
    gap_ok = np.isfinite(med_gap) and med_gap > 0
    if a.noise == "gap" and not gap_ok:
        return None
    if a.noise == "global" or not gap_ok:
        return "global", med_g, sig_g, med_g, med_gap
    return "gap", med_gap, sig_gap, med_g, med_gap


def process(path, rel, a, out_root):
    out_path = out_root / rel
    if out_path.exists() and not a.overwrite:
        return dict(file=str(rel), status=f"уже есть {out_path} — пропущен (--overwrite)")
    exp = MSExperiment()
    MzMLFile().load(str(path), exp)
    spectra = exp.getSpectra()          # копии; изменённые вернём через setSpectra
    ms1 = [s for s in spectra if s.getMSLevel() == 1]
    if not ms1:
        return dict(file=str(rel), status="нет MS1-спектров — пропущен")

    peaks = [tuple(np.asarray(x, float) for x in s.get_peaks()) for s in ms1]
    all_mz = np.concatenate([m for m, _ in peaks])
    all_I = np.concatenate([i for _, i in peaks])
    centroid = looks_centroided(peaks)
    row = dict(file=str(rel), type="centroid" if centroid else "profile",
               scans=len(ms1), points_before=len(all_I),
               peaks_before=count_maxima(None, [i for _, i in peaks], 0) if not centroid else len(all_I))
    if centroid and not a.allow_centroid:
        row["status"] = "центроидный — пропущен (шумовой фон срезан, S/N не оценить; --allow-centroid)"
        return row

    est = estimate_noise(all_mz, all_I, a)
    if est is None:
        row["status"] = "нет пустых зон дефекта масс для оценки шума (--noise auto/global) — пропущен"
        return row
    src, noise, sigma, med_g, med_gap = est
    if not (noise > 0):
        row["status"] = "не удалось оценить шум — пропущен"
        return row

    thr = a.sn * noise
    hi = np.percentile(all_I, a.high) if a.high else np.inf

    kept_I, kept_mz = [], []
    for s, (mz, I) in zip(ms1, peaks):
        mask = (I >= thr) & (I < hi)
        s.set_peaks((mz[mask], I[mask]))
        s.setMetaValue("noise_level", float(noise))
        s.setMetaValue("noise_estimate", src)
        s.setMetaValue("SN_threshold", float(a.sn))
        s.setMetaValue("intensity_threshold", float(thr))
        if np.isfinite(hi):
            s.setMetaValue("intensity_upper_cut", float(hi))
        kept_mz.append(mz[mask])
        kept_I.append(I[mask])

    exp.setSpectra(spectra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f = MzMLFile()
    opts = f.getOptions()
    opts.setCompression(True)
    f.setOptions(opts)
    f.store(str(out_path), exp)

    if a.masslist:
        ml = out_path.with_suffix(".masslist.csv")
        np.savetxt(ml, np.column_stack([np.concatenate(kept_mz), np.concatenate(kept_I)]),
                   delimiter=",", header="mass,intensity", comments="", fmt="%.7f,%.6g")

    peaks_after = (count_maxima(None, kept_I, thr) if not centroid
                   else int(sum(len(i) for i in kept_I)))
    row.update(
        noise_source=src, noise_level=f"{noise:.4g}", noise_sigma=f"{sigma:.4g}",
        noise_global=f"{med_g:.4g}", noise_gap=f"{med_gap:.4g}" if np.isfinite(med_gap) else "",
        SN=a.sn, intensity_threshold=f"{thr:.4g}",
        # перцентиль, при котором np.percentile (как в HumSpectra) даёт ровно
        # наименьшую точку >= порога: ранг k = число точек ниже порога
        equivalent_percentile=repr(100 * int(np.count_nonzero(all_I < thr)) / (len(all_I) - 1)),
        SN_sigma=f"{(thr - noise) / sigma:.2f}" if sigma > 0 else "",
        upper_cut=f"{hi:.4g}" if np.isfinite(hi) else "",
        points_after=int(sum(len(i) for i in kept_I)), peaks_after=peaks_after,
        output=str(out_path), status="ok",
    )
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="папка с .mzML (поиск во всех подпапках)")
    ap.add_argument("--sn", type=float, default=5.0, help="порог S/N = I / медиана шума (по умолчанию 5)")
    ap.add_argument("--noise", choices=["auto", "gap", "global"], default="auto",
                    help="оценка шума: auto — gap, а если нет пустых зон, то global")
    ap.add_argument("--high", type=float, default=0,
                    help="верхний перцентиль для отсечки сильных точек (0 — не отсекать)")
    ap.add_argument("--out", type=Path, help="выходная папка (по умолчанию ПАПКА/SN_<значение>)")
    ap.add_argument("--masslist", action="store_true", help="дополнительно сохранить mass,intensity в CSV")
    ap.add_argument("--allow-centroid", action="store_true", help="обрабатывать и центроидные файлы")
    ap.add_argument("--overwrite", action="store_true", help="перезаписывать существующие результаты")
    ap.add_argument("--hc-max", type=float, default=2.2)
    ap.add_argument("--oc-min", type=float, default=0.0)
    ap.add_argument("--hc-min", type=float, default=0.2)
    ap.add_argument("--oc-max", type=float, default=1.2)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--min-gap", type=float, default=0.15)
    a = ap.parse_args()

    root = a.folder.resolve()
    out_root = (a.out or root / f"SN_{a.sn:g}").resolve()
    files = list(find_mzml(root, out_root))
    if not files:
        sys.exit(f"В {root} (и подпапках) нет .mzML")
    print(f"Найдено файлов: {len(files)}; S/N >= {a.sn:g}; результат: {out_root}\n")

    rows = []
    for p in files:
        rel = p.relative_to(root)
        print(f"→ {rel}", flush=True)
        try:
            r = process(p, rel, a, out_root)
        except Exception as e:                       # один битый файл не останавливает пакет
            r = dict(file=str(rel), status=f"ошибка: {e}")
        rows.append(r)
        if r.get("status") == "ok":
            print(f"   шум {r['noise_level']} ({r['noise_source']}), порог {r['intensity_threshold']}"
                  f" ≈ {float(r['equivalent_percentile']):.3f}-й перцентиль; пиков {r['peaks_before']} → {r['peaks_after']}")
        else:
            print(f"   {r['status']}")

    out_root.mkdir(parents=True, exist_ok=True)
    summary = out_root / "summary.csv"
    merged = {}
    if summary.exists():                       # строки прошлых запусков сохраняются
        with open(summary, newline="", encoding="utf-8-sig") as f:
            merged = {r["file"]: r for r in csv.DictReader(f)}
    for r in rows:
        if r.get("status", "").startswith("уже есть") and r["file"] in merged:
            continue
        merged[r["file"]] = r
    all_rows = [merged[k] for k in sorted(merged)]
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(summary, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(all_rows)

    ok = [r for r in rows if r.get("status") == "ok"]
    print(f"\nОбработано {len(ok)} из {len(rows)}. Сводка: {summary}")
    if ok:
        eq = [float(r["equivalent_percentile"]) for r in ok]
        print(f"S/N {a.sn:g} соответствует перцентилям {min(eq):.3f}–{max(eq):.3f}")
        print("В HumSpectra: mraw.extract_mass_list(путь_к_новому_файлу, low_percentile=0)")


if __name__ == "__main__":
    main()
