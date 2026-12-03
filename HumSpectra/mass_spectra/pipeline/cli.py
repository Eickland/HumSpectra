"""CLI: describe / run / provenance-export / replay / compare (этап 1.7)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import pandas as pd


def _registry():
    from .run import _default_registry
    return _default_registry()


def cmd_describe(args) -> int:
    cards = _registry().describe(args.stage)
    if args.json:
        print(json.dumps(cards, ensure_ascii=False, indent=1))
        return 0
    for c in cards:
        print(f"{c['stage']:12s} {c['id']:24s} {c['version']:8s} "
              f"{'det' if c['deterministic'] else 'non-det'}  {c['description']}")
    return 0


def cmd_run(args) -> int:
    from .run import run_batch
    res = run_batch(args.inputs, args.out, blank=args.blank, jobs=args.jobs,
                    groups=None, provenance=not args.no_provenance,
                    msconvert=args.msconvert)
    print(f"spectra: {len(res['qc'])}; quality: "
          f"{res['qc']['quality'].value_counts().to_dict() if len(res['qc']) else {}}")
    print(f"results: {args.out}")
    return 0


def cmd_export(args) -> int:
    from .db import ProvenanceDB
    with ProvenanceDB(args.db) as db:
        rows = db.steps(run_id=args.run) if args.run else db.steps()
    if not rows:
        print("no steps", file=sys.stderr)
        return 1
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"exported {len(rows)} steps -> {args.out}")
    return 0


def cmd_replay(args) -> int:
    from .db import ProvenanceDB
    from .replay import replay_run
    with ProvenanceDB(args.db) as db:
        report = replay_run(db, args.run, _registry(), new_run_id=args.new_run)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["n_diff"] == 0 else 1


def cmd_compare(args) -> int:
    from .db import ProvenanceDB
    from .replay import compare_runs
    with ProvenanceDB(args.db) as db:
        report = compare_runs(db, args.run_a, args.run_b)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["n_diff"] == 0 else 1


def cmd_dataset_replay(args) -> int:
    from .db import ProvenanceDB
    from .replay import replay_dataset_run
    with ProvenanceDB(args.db) as db:
        report = replay_dataset_run(db, args.run, new_run_id=args.new_run)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if report["n_diff"] == 0 else 1


def cmd_web(args) -> int:
    import uvicorn
    from .tools import MsconvertNotFound
    from .web import create_app
    try:
        app = create_app(allowed_roots=args.root, work_dir=args.work_dir,
                         msconvert=args.msconvert)
    except (MsconvertNotFound, ValueError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2
    print(f"HumSpectra web: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_doctor(args) -> int:
    """Показать, какой msconvert найден, и при необходимости сохранить путь."""
    from . import settings
    from .tools import MSCONVERT_ENV, describe_msconvert, resolve_msconvert
    if args.set_msconvert is not None:
        value = args.set_msconvert.strip()
        try:
            if not value:
                settings.set_msconvert(None)
                print("msconvert: настройка сброшена")
            else:
                try:
                    path = resolve_msconvert(value)
                except Exception as exc:  # noqa: BLE001 — CLI-граница
                    print(str(exc), file=sys.stderr)
                    return 2
                settings.set_msconvert(str(path))
                print(f"msconvert: сохранён {path}")
        except OSError as exc:
            print(f"не удалось сохранить настройки: {exc}", file=sys.stderr)
            return 2
    info = describe_msconvert()
    if args.json:
        print(json.dumps({"settings_path": str(settings.settings_path()), **info},
                         ensure_ascii=False, indent=1))
    elif info["found"]:
        version = f" ({info['version']})" if info["version"] else ""
        sources = {"explicit": "явный путь", "env": f"переменная {MSCONVERT_ENV}",
                   "settings": "сохранённая настройка", "PATH": "PATH",
                   "known-dirs": "стандартный каталог ProteoWizard"}
        print(f"msconvert: {info['path']}{version}")
        print(f"источник: {sources.get(info['source'], info['source'])}")
    else:
        print(str(info["error"]))
    return 0 if info["found"] else 1


def cmd_paper(args) -> int:
    from pathlib import Path
    import pandas as pd
    from .paper import export_paper
    d = Path(args.dataset)
    features = pd.read_csv(d / "dataset_features.csv")
    long = pd.read_csv(d / "dataset_long.csv")
    stats = pd.read_csv(d / "dataset_statistics.csv") if (d / "dataset_statistics.csv").exists() else pd.DataFrame()
    prov = None
    if args.db and args.run:
        from .db import ProvenanceDB
        with ProvenanceDB(args.db) as db:
            prov = {"run_id": args.run, "steps": db.steps(run_id=args.run)}
    out = export_paper(args.out, features, long, stats, title=args.title or "",
                       project=args.project or "", provenance=prov)
    print(f"paper -> {out}")
    return 0


def cmd_dataset(args) -> int:
    from .dataset import run_dataset
    groups = dict(g.split("=", 1) for g in args.group) if args.group else None
    if args.db:
        from .dataset_run import run_dataset_recorded
        from .db import ProvenanceDB
        with ProvenanceDB(args.db) as db:
            if args.project:
                db.upsert_project(args.project, args.project_name or args.project)
            if args.experiment:
                db.upsert_experiment(args.experiment, args.project, args.experiment)
            res = run_dataset_recorded(args.results, args.out, groups=groups, db=db,
                                       project_id=args.project,
                                       experiment_id=args.experiment)
    else:
        res = run_dataset(args.results, args.out, groups=groups)
    print(f"features: {len(res['features'])}; samples: {len(res['samples'])}; "
          f"statistics: {len(res['statistics'])}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="humspectra-ms", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("describe", help="список алгоритмов и JSON Schema")
    p.add_argument("--stage"); p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("run", help="обработать серию и записать провенанс")
    p.add_argument("inputs"); p.add_argument("out")
    p.add_argument("--blank"); p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--msconvert", metavar="ПУТЬ", default=None,
                   help="путь к msconvert (по умолчанию — автопоиск)")
    p.add_argument("--no-provenance", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("provenance-export", help="выгрузить step'ы в CSV")
    p.add_argument("--db", required=True); p.add_argument("--out", required=True)
    p.add_argument("--run")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("replay", help="повторить run и сравнить хэши")
    p.add_argument("--db", required=True); p.add_argument("--run", required=True)
    p.add_argument("--new-run")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("compare", help="сравнить два run")
    p.add_argument("--db", required=True); p.add_argument("--run-a", required=True)
    p.add_argument("--run-b", required=True)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("dataset", help="align/consolidate/statistics по папке результатов")
    p.add_argument("--results", required=True); p.add_argument("--out", required=True)
    p.add_argument("--group", action="append", default=[], metavar="ИМЯ=REGEX")
    p.add_argument("--db"); p.add_argument("--project"); p.add_argument("--project-name")
    p.add_argument("--experiment")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("dataset-replay", help="повторить dataset-run и сравнить хэши")
    p.add_argument("--db", required=True); p.add_argument("--run", required=True)
    p.add_argument("--new-run")
    p.set_defaults(func=cmd_dataset_replay)

    p = sub.add_parser("paper", help="methods + таблицы S1–S3 + checksums")
    p.add_argument("--dataset", required=True); p.add_argument("--out", required=True)
    p.add_argument("--title"); p.add_argument("--project")
    p.add_argument("--db"); p.add_argument("--run")
    p.set_defaults(func=cmd_paper)

    p = sub.add_parser("web", help="локальный браузерный интерфейс")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", action="append", default=[], metavar="ПАПКА")
    p.add_argument("--work-dir", default=None)
    p.add_argument("--msconvert", metavar="ПУТЬ", default=None,
                   help="путь к msconvert (по умолчанию — автопоиск)")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("doctor", help="проверить/настроить msconvert")
    p.add_argument("--set-msconvert", metavar="ПУТЬ", default=None,
                   help="сохранить путь к msconvert (\"\" — сбросить настройку)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
