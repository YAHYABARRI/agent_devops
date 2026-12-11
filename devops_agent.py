"""Analyze a CI log or a build from the project dataset."""

from __future__ import annotations

import argparse
import codecs
import csv
import json
import sys
from collections.abc import Generator, Iterable, Mapping
from contextlib import closing
from pathlib import Path

from ci_diagnostics import Diagnosis, diagnose


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_DATASET = PROJECT_DIR / "classified_ci_builds.csv"
DEMO_DATASET = PROJECT_DIR / "examples" / "demo_ci_builds.csv"
BUILD_COLUMNS = ("id", "repo_owner", "repo_name", "workflow_name")


def find_build(rows: Iterable[Mapping[str, object]], build_id: str) -> Mapping[str, object]:
    match = None
    for row in rows:
        if row.get("id") is None or str(row["id"]) != build_id:
            continue
        if match is not None:
            raise ValueError(f"Identifiant de build ambigu dans le jeu de données ({build_id}).")
        match = row
    if match is None:
        raise ValueError(f"Build {build_id} introuvable dans le jeu de données.")
    return match


def iter_csv_builds(path: Path) -> Generator[Mapping[str, object], None, None]:
    # The dataset includes multiline log fields larger than the default CSV limit.
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(max(previous_limit, min(path.stat().st_size, 2**31 - 1)))
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = csv.DictReader(file)
            if not rows.fieldnames or not {"id", "log_text"}.issubset(rows.fieldnames):
                raise ValueError("Le CSV doit contenir les colonnes id et log_text.")
            yield from rows
    finally:
        csv.field_size_limit(previous_limit)


def iter_parquet_builds(path: Path) -> Generator[Mapping[str, object], None, None]:
    try:
        from pyarrow import ArrowException
        from pyarrow.parquet import ParquetFile
    except ImportError as error:
        raise ValueError("La lecture du Parquet nécessite pyarrow (python -m pip install pyarrow).") from error

    try:
        with ParquetFile(path) as file:
            columns = file.schema_arrow.names
            if "id" not in columns or not {"log_text", "logs"}.intersection(columns):
                raise ValueError("Le Parquet doit contenir id et une colonne log_text ou logs.")
            log_column = "log_text" if "log_text" in columns else "logs"
            selected = [column for column in (*BUILD_COLUMNS, log_column) if column in columns]
            batches = file.iter_batches(batch_size=16, columns=selected)
            for batch in batches:
                yield from batch.to_pylist()
    except ArrowException as error:
        raise ValueError(f"Impossible de lire le Parquet {path} ({error}).") from error


def iter_builds(path: Path) -> Generator[Mapping[str, object], None, None]:
    if path.suffix.lower() == ".csv":
        return iter_csv_builds(path)
    elif path.suffix.lower() == ".parquet":
        return iter_parquet_builds(path)
    raise ValueError("Le jeu de données doit être un fichier .csv ou .parquet.")


def parse_build(row: Mapping[str, object]) -> tuple[str, dict[str, str]]:
    if row.get("id") is None or row["id"] == "":
        raise ValueError("Une ligne du jeu de données ne contient pas d’identifiant de build.")
    build_id = str(row["id"])

    if "logs" in row:
        try:
            from classify_ci_logs import flatten_logs
        except ImportError as error:
            raise ValueError("La lecture des logs bruts Parquet nécessite pandas (python -m pip install pandas).") from error
        log = flatten_logs(row["logs"])
    else:
        value = row.get("log_text")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"La colonne log_text du build {build_id} doit contenir du texte.")
        log = value or ""

    build = {column: str(row[column]) for column in BUILD_COLUMNS if row.get(column)}
    build["id"] = build_id
    return log, build


def load_build(path: Path, build_id: str) -> tuple[str, dict[str, str]]:
    with closing(iter_builds(path)) as rows:
        return parse_build(find_build(rows, build_id))


def write_dashboard(dataset: Path, destination: Path) -> int:
    if destination.suffix.lower() != ".html":
        raise ValueError("Le tableau de bord doit être enregistré dans un fichier .html.")
    template = PROJECT_DIR / "dashboard_template.html"
    if destination.resolve() in {template.resolve(), dataset.resolve()}:
        raise ValueError("Choisissez un autre nom de fichier pour le tableau de bord.")

    reports = []
    with closing(iter_builds(dataset)) as rows:
        for row in rows:
            log, build = parse_build(row)
            reports.append({"build": build, **diagnose(log)})

    payload = json.dumps({"dataset": dataset.name, "reports": reports}).replace("<", "\\u003c")
    html = template.read_text(encoding="utf-8").replace("__DASHBOARD_DATA__", payload, 1)
    destination.write_text(html, encoding="utf-8")
    return len(reports)


def read_log(source: str) -> str:
    content = sys.stdin.buffer.read() if source == "-" else Path(source).read_bytes()
    encoding = "utf-16" if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    return content.decode(encoding, errors="replace")


def print_report(report: Diagnosis, build: dict[str, str]) -> None:
    if build:
        repository = "/".join(build[column] for column in ("repo_owner", "repo_name") if column in build)
        details = [f"Build {build['id']}", repository, build.get("workflow_name", "")]
        print(" — ".join(detail for detail in details if detail))
    print(f"Diagnostic — {report['category']}")
    print(report["summary"])
    if report["evidence"]:
        print("\nLignes du journal")
        for sample in report["evidence"]:
            print(f"  L{sample['line']}  {sample['text']}")
    print("\nVérifications proposées")
    for step in report["next_steps"]:
        print(f"  - {step}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostiquer un échec de build CI à partir de son journal.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", help="Fichier journal local ou - pour lire l’entrée standard.")
    source.add_argument("--build-id", help="Identifiant du build dans le jeu de données.")
    source.add_argument(
        "--dashboard", type=Path, nargs="?", const=Path("dashboard_ci.html"), metavar="HTML",
        help="Générer un tableau de bord interactif (par défaut dashboard_ci.html).",
    )
    parser.add_argument("--dataset", type=Path, help="CSV ou Parquet local (par défaut le CSV classé ou la démo).")
    parser.add_argument("--format", choices=("text", "json"), help="Format du rapport individuel (par défaut text).")
    args = parser.parse_args()
    if args.dataset is not None and args.log is not None:
        parser.error("--dataset s’utilise avec --build-id ou --dashboard.")
    if args.dashboard is not None and args.format is not None:
        parser.error("--format s’utilise avec --build-id ou --log.")

    dataset = args.dataset or (LOCAL_DATASET if LOCAL_DATASET.is_file() else DEMO_DATASET)
    try:
        if args.dashboard is not None:
            total = write_dashboard(dataset, args.dashboard)
            print(f"Tableau de bord généré avec {total} builds — {args.dashboard.resolve()}")
            return
        if args.build_id is not None:
            log, build = load_build(dataset, args.build_id)
        else:
            log, build = read_log(args.log), {}
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    report = diagnose(log)
    if args.format == "json":
        print(json.dumps({"build": build, **report} if build else report, indent=2))
    else:
        print_report(report, build)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
