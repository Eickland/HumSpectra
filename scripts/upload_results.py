#!/usr/bin/env python3
"""
Загрузка результатов конвейера FT-ICR MS (scripts/ftms_pipeline.py / run_batch) на сервер MassSpectrumWeb.

Передаются только formulas/<проба>.csv и qc/<проба>.json (пики и mzML остаются на компьютере). Сервер сопоставляет
пробы с лабораторным журналом по шифру, пересчитывает дескрипторы и хранит историю загрузок; повторная загрузка
того же CSV ничего не дублирует.

Примеры
-------
python scripts/upload_results.py D:/lab/final_spectra
python scripts/upload_results.py D:/lab/final_spectra --project "Байкал-Солзан" --only ADOM-SLB-1_000001 ADOM-SLB-2_000001
python scripts/upload_results.py D:/lab/final_spectra --url https://ms.example.ru/api/upload --key XXXX

Адрес и ключ по умолчанию — из secret_uploader.json: {"API_URL": "https://…/api/upload", "API_KEY": "…"}
(путь — --secret или переменная MSWEB_SECRET; по умолчанию C:/Users/Kirill/Desktop/Lab/secret_uploader.json).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests

DEFAULT_SECRET = os.getenv("MSWEB_SECRET", r"C:\Users\Kirill\Desktop\Lab\secret_uploader.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="папка результатов run_batch (в ней formulas/ и qc/)")
    ap.add_argument("--project", help="проект для проб, у которых его ещё нет в журнале")
    ap.add_argument("--only", nargs="*", help="загрузить только эти пробы")
    ap.add_argument("--url"); ap.add_argument("--key")
    ap.add_argument("--secret", default=DEFAULT_SECRET, help="JSON с API_URL и API_KEY")
    ap.add_argument("--dry-run", action="store_true", help="только показать, что будет загружено")
    a = ap.parse_args()

    url, key = a.url, a.key
    if not (url and key):
        try:
            s = json.loads(Path(a.secret).read_text(encoding="utf-8"))
            url, key = url or s["API_URL"], key or s["API_KEY"]
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Нет адреса/ключа: задайте --url и --key или файл {a.secret} ({e})")

    root = Path(a.results)
    fdir = root / "formulas" if (root / "formulas").is_dir() else root
    files = sorted(fdir.glob("*.csv"))
    if a.only:
        files = [f for f in files if f.stem in set(a.only)]
    if not files:
        sys.exit(f"В {fdir} нет CSV формул")
    print(f"Проб к загрузке: {len(files)} → {url}")
    ok = err = 0
    with requests.Session() as s:
        s.headers["X-API-Key"] = key
        for f in files:
            qc = root / "qc" / f"{f.stem}.json"
            if a.dry_run:
                print(f"  {f.stem}: {f.name}{' + qc' if qc.exists() else ' (без qc)'}")
                continue
            parts = {"formulas": (f.name, f.read_bytes(), "text/csv")}
            if qc.exists():
                parts["qc"] = (qc.name, qc.read_bytes(), "application/json")
            data = {"sample": f.stem}
            if a.project:
                data["project"] = a.project
            try:
                r = s.post(url, files=parts, data=data, timeout=300)
                res = r.json().get("results", [{}])[0] if r.headers.get("content-type", "").startswith("application/json") else {}
            except Exception as e:  # noqa: BLE001
                print(f"  ❗ {f.stem}: {e}"); err += 1; continue
            if r.ok and res.get("status") != "error":
                st = {"created": "загружено", "unchanged": "без изменений"}.get(res.get("status"), res.get("status"))
                print(f"  ✅ {res.get('sample', f.stem)}: {st}, формул {res.get('n_formulas')}"); ok += 1
            else:
                print(f"  ❌ {f.stem}: {r.status_code} {res.get('error') or r.text[:200]}"); err += 1
    if not a.dry_run:
        print(f"Готово: успешно {ok}, ошибок {err}")
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
