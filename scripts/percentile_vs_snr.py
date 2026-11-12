#!/usr/bin/env python3
"""
Соотнесение порога по перцентилю (как в HumSpectra) с отношением сигнал/шум.

Как HumSpectra считает перцентиль (raw_data_process.extract_mass_list и
прежняя extract_mass_list_percentile):
    * берутся ВСЕ точки ВСЕХ MS1-спектров файла (профиль — это точки, а не пики),
      включая нулевые;
    * нижний порог  lo = np.percentile(все_интенсивности, low_percentile),
      верхний порог hi = np.percentile(..., high_percentile);
    * в список масс уходят точки с lo <= I < hi.
  Новая версия extract_mass_list к центроидным файлам перцентиль не применяет
  (берёт все пики), старая — применяла к пикам. Для центроидных файлов S/N
  этим скриптом оценивается ненадёжно (шумовой фон уже срезан) — они помечаются.

Что делает скрипт для каждого .mzML в папке:
  1. Считает порог по перцентилю ровно так же, как HumSpectra.
  2. Оценивает уровень шума двумя независимыми способами:
     • global — по всем ненулевым точкам с итеративным σ-клиппингом
       (точки сигнала отбрасываются, остаётся шумовой фон);
     • gap — по «пустым» областям дефекта масс: при каждой номинальной массе M
       выбираются точки, дробная часть m/z которых лежит вне диапазона,
       возможного для однозарядных ионов CHONS природного ОВ.
       Работает при m/z ниже ~500–600, выше окно закрывается.
  3. Пересчитывает порог в S/N:
       SN_med   = I_порог / медиана_шума          (кратность над уровнем шума)
       SN_sigma = (I_порог − медиана_шума) / σ_шума, σ = 1.4826·MAD
     и показывает, как меняется S/N по диапазону m/z (шум по участкам).
  4. Обратная задача: какой перцентиль соответствует S/N = 3, 4, 5, 6, 10
     и сколько пиков (локальных максимумов профиля) остаётся.

Запуск:
    python3 percentile_vs_snr.py ПАПКА_С_MZML
    python3 percentile_vs_snr.py ПАПКА --low 99 99.3 99.5 99.7 --high 99.99 --sn 3 5 10

Результат: таблицы в консоли и в ПАПКА/percentile_vs_snr/ :
    percentile_to_snr.csv — перцентиль → порог → S/N (по файлам)
    snr_to_percentile.csv — S/N → порог → перцентиль, число пиков
    noise.csv             — оценки шума по файлам и по участкам m/z
Нужны numpy; pyopenms используется, если установлен (как в HumSpectra),
иначе mzML читается встроенным парсером.
"""
import argparse
import base64
import csv
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ чтение mzML

def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _read_mzml_builtin(path, ms_level):
    out = []
    for _, el in ET.iterparse(str(path), events=("end",)):
        if _local(el.tag) != "spectrum":
            continue
        level = None
        for cv in el:
            if _local(cv.tag) == "cvParam" and cv.get("accession") == "MS:1000511":
                level = int(cv.get("value"))
        if level == ms_level:
            mz = it = None
            for bda in el.iter():
                if _local(bda.tag) != "binaryDataArray":
                    continue
                acc = {c.get("accession") for c in bda if _local(c.tag) == "cvParam"}
                if acc & {"MS:1002312", "MS:1002313", "MS:1002314"}:
                    sys.exit(f"{path.name}: numpress не поддерживается встроенным парсером — установите pyopenms")
                raw = base64.b64decode(next(c for c in bda if _local(c.tag) == "binary").text or "")
                if "MS:1000574" in acc:
                    raw = zlib.decompress(raw)
                arr = np.frombuffer(raw, dtype="<f8" if "MS:1000523" in acc else "<f4").astype(float)
                if "MS:1000514" in acc:
                    mz = arr
                elif "MS:1000515" in acc:
                    it = arr
            if mz is not None and it is not None:
                out.append((mz, it))
        el.clear()
    return out


def read_spectra(path, ms_level=1):
    try:
        from pyopenms import MSExperiment, MzMLFile  # type: ignore
    except ImportError:
        return _read_mzml_builtin(path, ms_level)
    exp = MSExperiment()
    MzMLFile().load(str(path), exp)
    return [tuple(np.asarray(a, float) for a in s.get_peaks())
            for s in exp if s.getMSLevel() == ms_level]


def looks_centroided(peaks, max_rel_step=2e-6):
    """Та же эвристика, что в HumSpectra (_looks_centroided)."""
    steps = [np.median(np.diff(mz) / mz[:-1]) for mz, _ in peaks if len(mz) > 10]
    return bool(steps) and float(np.median(steps)) > max_rel_step

# ------------------------------------------------------------------ шум

def robust_noise(I, n_sigma=3.0, iters=20):
    """Медиана и σ (1.4826·MAD) шумового фона с итеративным σ-клиппингом."""
    x = I[I > 0]
    if len(x) < 50:
        return np.nan, np.nan, 0
    for _ in range(iters):
        med = np.median(x)
        sig = 1.4826 * np.median(np.abs(x - med))
        if sig <= 0:
            break
        keep = x <= med + n_sigma * sig
        if keep.all():
            break
        x = x[keep]
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med))), len(x)


def gap_mask(mz, hc_max, oc_min, hc_min, oc_max, margin, min_width):
    """
    Точки в «пустых» областях дефекта масс для однозарядных ионов CHO(NS).
    Дефект массы формулы растёт примерно пропорционально массе: d ≈ m·k,
    где k зависит от H/C и O/C. Для массы m допустимый дефект
    [m·k_lo − margin, m·k_hi + margin]; k_hi — самые насыщенные ионы
    (H/C = hc_max, O/C = oc_min), k_lo — самые окисленные (H/C = hc_min,
    O/C = oc_max). Всё, что вне этого интервала (по модулю 1 Да), — пустая зона.
    """
    dH, dO = 1.007825 - 1, 15.994915 - 16

    def k(hc, oc):
        return (hc * dH + oc * dO) / (12 + hc * 1.007825 + oc * 15.994915)

    d_lo = mz * k(hc_min, oc_max) - margin
    d_hi = mz * k(hc_max, oc_min) + margin
    allowed = d_hi - d_lo
    pos = np.mod(mz - d_lo, 1.0)          # положение внутри «окна» номинальной массы
    return (pos > allowed) & (1.0 - allowed >= min_width)


def count_maxima(mz_list, I_list, thr_lo, thr_hi=np.inf):
    """Число локальных максимумов профиля с thr_lo <= I < thr_hi."""
    n = 0
    for I in I_list:
        if len(I) < 3:
            continue
        mid = I[1:-1]
        is_max = (mid >= I[:-2]) & (mid > I[2:])
        n += int(np.count_nonzero(is_max & (mid >= thr_lo) & (mid < thr_hi)))
    return n


# ------------------------------------------------------------------ основной расчёт

def analyse(path, a):
    spectra = read_spectra(path)
    if not spectra:
        return None
    mzs = [s[0] for s in spectra]
    Is = [s[1] for s in spectra]
    all_mz = np.concatenate(mzs)
    all_I = np.concatenate(Is)
    centroid = looks_centroided(spectra)

    med_g, sig_g, n_g = robust_noise(all_I)
    gm = gap_mask(all_mz, a.hc_max, a.oc_min, a.hc_min, a.oc_max, a.margin, a.min_gap)
    med_gap, sig_gap, n_gap = robust_noise(all_I[gm]) if gm.sum() >= 50 else (np.nan, np.nan, 0)

    # шум по участкам m/z (σ-клиппинг внутри каждого участка)
    edges = np.arange(np.floor(all_mz.min() / a.bin) * a.bin, all_mz.max() + a.bin, a.bin)
    bins = []
    for lo_e, hi_e in zip(edges[:-1], edges[1:]):
        sel = (all_mz >= lo_e) & (all_mz < hi_e)
        if sel.sum() < 200:
            continue
        m, s, _ = robust_noise(all_I[sel])
        if np.isfinite(m) and m > 0:
            bins.append((lo_e, hi_e, m, s))

    base = dict(file=path.name, scans=len(spectra), points=len(all_I),
                zero_points_pct=round(100 * np.mean(all_I == 0), 2),
                type="centroid" if centroid else "profile")
    noise_rows = [dict(base, region="global (σ-клиппинг)", mz_from=f"{all_mz.min():.1f}",
                       mz_to=f"{all_mz.max():.1f}", noise_median=f"{med_g:.4g}",
                       noise_sigma=f"{sig_g:.4g}", n_points=n_g),
                  dict(base, region="gap (пустые дефекты масс)", mz_from="", mz_to="",
                       noise_median=f"{med_gap:.4g}", noise_sigma=f"{sig_gap:.4g}", n_points=n_gap)]
    for lo_e, hi_e, m, s in bins:
        noise_rows.append(dict(base, region="участок", mz_from=f"{lo_e:g}", mz_to=f"{hi_e:g}",
                               noise_median=f"{m:.4g}", noise_sigma=f"{s:.4g}", n_points=""))

    # основной уровень шума для пересчёта: gap, если он есть, иначе global
    noise = med_gap if np.isfinite(med_gap) and med_gap > 0 else med_g
    sigma = sig_gap if np.isfinite(med_gap) and med_gap > 0 else sig_g
    noise_src = "gap" if noise is med_gap else "global"
    hi_thr = np.percentile(all_I, a.high) if a.high else np.inf
    bin_med = np.array([b[2] for b in bins]) if bins else np.array([np.nan])

    p_rows = []
    for p in a.low:
        thr = float(np.percentile(all_I, p))          # ровно как в HumSpectra
        kept = int(np.count_nonzero((all_I >= thr) & (all_I < hi_thr)))
        p_rows.append(dict(
            file=path.name, type=base["type"], low_percentile=p, threshold=f"{thr:.4g}",
            SN_med=f"{thr / noise:.2f}" if noise > 0 else "",
            SN_sigma=f"{(thr - noise) / sigma:.2f}" if sigma > 0 else "",
            SN_med_global=f"{thr / med_g:.2f}" if med_g > 0 else "",
            SN_med_gap=f"{thr / med_gap:.2f}" if np.isfinite(med_gap) and med_gap > 0 else "",
            SN_med_by_mz=f"{np.nanmin(thr / bin_med):.2f}–{np.nanmax(thr / bin_med):.2f}",
            noise_source=noise_src, points_kept=kept,
            peaks_kept=count_maxima(mzs, Is, thr, hi_thr),
        ))

    s_rows = []
    for sn in a.sn:
        thr = sn * noise
        s_rows.append(dict(
            file=path.name, type=base["type"], SN_med=sn, threshold=f"{thr:.4g}",
            equivalent_percentile=f"{100 * np.mean(all_I < thr):.3f}",
            peaks_kept=count_maxima(mzs, Is, thr, hi_thr),
            noise_source=noise_src,
        ))

    high_info = None
    if a.high:
        high_info = dict(file=path.name, high_percentile=a.high, threshold=f"{hi_thr:.4g}",
                         SN_med=f"{hi_thr / noise:.1f}" if noise > 0 else "",
                         peaks_cut_above=count_maxima(mzs, Is, hi_thr))
    return noise_rows, p_rows, s_rows, high_info


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_table(rows, cols, head):
    table = [head] + [[str(r.get(c, "")) for c in cols] for r in rows]
    widths = [max(len(t[i]) for t in table) for i in range(len(head))]
    for t in table:
        print("  ".join(c.rjust(w) for c, w in zip(t, widths)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="папка с .mzML (ищется и во вложенных папках)")
    ap.add_argument("--low", type=float, nargs="+", default=[99.0, 99.3, 99.5, 99.7, 99.8, 99.9],
                    help="нижние перцентили, как low_percentile в HumSpectra")
    ap.add_argument("--high", type=float, default=99.99,
                    help="верхний перцентиль (0 — не использовать)")
    ap.add_argument("--sn", type=float, nargs="+", default=[3, 4, 5, 6, 10],
                    help="целевые S/N для обратного пересчёта")
    ap.add_argument("--bin", type=float, default=100, help="ширина участка m/z для локального шума")
    ap.add_argument("--hc-max", type=float, default=2.2, help="H/C самых насыщенных ионов (граница gap)")
    ap.add_argument("--oc-min", type=float, default=0.0)
    ap.add_argument("--hc-min", type=float, default=0.2)
    ap.add_argument("--oc-max", type=float, default=1.2)
    ap.add_argument("--margin", type=float, default=0.03, help="запас к границам дефекта масс, Да")
    ap.add_argument("--min-gap", type=float, default=0.15, help="минимальная ширина пустой зоны, Да")
    a = ap.parse_args()

    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() == ".mzml")
    if not files:
        sys.exit(f"В {a.folder} нет .mzML")
    out_dir = a.folder / "percentile_vs_snr"
    out_dir.mkdir(exist_ok=True)

    noise_all, p_all, s_all, high_all = [], [], [], []
    for f in files:
        print(f"→ {f.name}", flush=True)
        res = analyse(f, a)
        if res is None:
            print("   нет MS1-спектров, пропущен")
            continue
        n, p, s, h = res
        noise_all += n
        p_all += p
        s_all += s
        if h:
            high_all.append(h)
        g, gp = n[0], n[1]
        print(f"   {g['type']}, сканов {g['scans']}, точек {g['points']}, нулевых {g['zero_points_pct']}%;"
              f" шум: global {g['noise_median']} (σ {g['noise_sigma']}), gap {gp['noise_median']}")
        if g["type"] == "centroid":
            print("   ⚠ центроидный файл: шумовой фон срезан при центроидировании, S/N занижен/ненадёжен")

    write_csv(out_dir / "percentile_to_snr.csv", p_all)
    write_csv(out_dir / "snr_to_percentile.csv", s_all)
    write_csv(out_dir / "noise.csv", noise_all)
    if high_all:
        write_csv(out_dir / "high_percentile.csv", high_all)

    print("\nПерцентиль → S/N  (SN_med = порог / медиана шума; SN_σ = (порог − медиана)/σ)")
    print_table(p_all, ["file", "low_percentile", "threshold", "SN_med", "SN_sigma", "SN_med_global",
                        "SN_med_gap", "SN_med_by_mz", "peaks_kept"],
                ["файл", "перц.", "порог", "S/N", "S/N σ", "S/N global", "S/N gap",
                 "S/N по m/z", "пиков"])

    print("\nS/N → эквивалентный перцентиль")
    print_table(s_all, ["file", "SN_med", "threshold", "equivalent_percentile", "peaks_kept"],
                ["файл", "S/N", "порог", "перцентиль", "пиков"])

    if high_all:
        print(f"\nВерхний перцентиль {a.high}: что он отрезает")
        print_table(high_all, ["file", "threshold", "SN_med", "peaks_cut_above"],
                    ["файл", "порог", "S/N", "пиков выше"])

    # сводка разброса между файлами
    for p in a.low:
        vals = [float(r["SN_med"]) for r in p_all if r["low_percentile"] == p and r["SN_med"]]
        if len(vals) > 1:
            print(f"\n{p}-й перцентиль: S/N от {min(vals):.1f} до {max(vals):.1f} "
                  f"(медиана {np.median(vals):.1f}) по {len(vals)} файлам", end="")
    print(f"\n\nТаблицы: {out_dir}")


if __name__ == "__main__":
    main()
