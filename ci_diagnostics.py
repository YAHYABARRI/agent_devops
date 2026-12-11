"""Detect CI failures from log messages and suggest checks for each category."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypedDict


class Evidence(TypedDict):
    line: int
    text: str


class Diagnosis(TypedDict):
    category: str
    summary: str
    evidence: list[Evidence]
    next_steps: list[str]


@dataclass(frozen=True)
class DiagnosticRule:
    category: str
    pattern: re.Pattern[str]
    summary: str
    next_steps: tuple[str, ...]


def rule(
    category: str,
    patterns: tuple[str, ...],
    summary: str,
    *next_steps: str,
) -> DiagnosticRule:
    return DiagnosticRule(category, re.compile("|".join(patterns), re.IGNORECASE), summary, next_steps)


# Specific errors take precedence over generic test and process summaries.
RULES = (
    rule(
        "dependency_installation",
        (
            r"^(?:error:\s*)?(?:no matching distribution found|could not find a version that satisfies)",
            r"^(?:error:\s*)?resolutionimpossible\b",
            r"^(?:npm err!|npm error)(?: code)?\s+(?:eresolve|etarget)\b",
            r"^(?:error:\s*)?failed (?:building|to build) (?:a wheel|wheels?)\b",
        ),
        "Une dépendance n’a pas pu être installée.",
        "Identifiez le paquet et la version cités, puis comparez-les aux versions disponibles pour le runner.",
        "Rejouez l’installation avec la même version du langage et le même fichier de dépendances que la CI.",
    ),
    rule(
        "import_or_module_error",
        (
            r"^(?:E\s+)?(?:modulenotfounderror|importerror):\s+\S",
            r"^error(?:\s+\[[\w_]+\])?:\s+cannot find (?:module|package)\b",
        ),
        "Un import a échoué pendant le build.",
        "Vérifiez le nom du module, sa présence dans les dépendances et l’interpréteur utilisé par l’étape.",
        "Rejouez l’import dans le même environnement que le build ou le test en échec.",
    ),
    rule(
        "coverage_failure",
        (
            r"^coverage failure:",
            r"^fail:?\s+required (?:test )?coverage\b.{0,80}not reached",
            r"^error:\s+(?:test )?coverage\b.{0,80}(?:below|does not meet)\b",
            r"^jest:\s+.{0,160}coverage threshold.{0,80}not met",
        ),
        "La couverture des tests est sous le seuil configuré.",
        "Consultez le rapport de couverture pour repérer les lignes ou branches non couvertes.",
        "Complétez les tests concernés puis relancez la mesure avec la configuration de la CI.",
    ),
    rule(
        "type_checking",
        (
            r"^\S.*?:\d+(?::\d+)?:?\s+(?:-\s+)?error:\s+.{1,400}\s+(?:\[[\w-]+\]|\(report\w+\))$",
            r"^\S.*?\(\d+,\d+\): error TS\d+:\s+\S",
            r"^error:\s+(?:mypy|pyright): commands failed\b",
        ),
        "Le vérificateur de types a signalé une erreur.",
        "Ouvrez le fichier et la ligne signalés pour vérifier les annotations et les types des valeurs utilisées.",
        "Relancez le vérificateur avec la version et la configuration appliquées en CI.",
    ),
    rule(
        "lint_or_formatting",
        (
            r"^would reformat\s+\S",
            r"^\+{3}\s+.{1,240}\s+\(reformatted\)$",
            r"^error:\s+.+?imports are incorrectly sorted and/or formatted",
            r"^valueerror:\s+\d+ files? should be restyled",
            r"^\S.*?:\d+:\d+:\s+[a-z]{1,4}\d{2,4}(?::|\s)\s*\S",
            r"^\S.*?:\d+:\d+:\s+local variable '[^']+' is assigned to but never used\b",
            r"^[\w][\w -]*\.{4,}failed\s*$",
            r"^error:\s+(?:black|ruff|flake8|pylint|isort|eslint|prettier): commands failed\b",
            r"^(?:\S+:\S+:\s+)?DEP00[1-9]\s+\S",
        ),
        "Un contrôle de style, de formatage ou d’analyse statique a échoué.",
        "Repérez le fichier et la règle signalés, puis rejouez le contrôle en échec avec la configuration du projet.",
        "Examinez les modifications proposées par l’outil avant de relancer le build.",
    ),
    rule(
        "environment_or_resource",
        (
            r"^(?:error:\s*)?(?:fatal:\s*)?(?:out of memory|no space left on device)\b",
            r"^(?:error|fatal):\s+.{0,120}\b(?:out of memory|no space left on device|permission denied)\b",
            r"^permissionerror:\s+\[errno 13\]\s+permission denied\b",
            r"^(?:process|container)\s+(?:was\s+)?(?:killed by signal 9|oomkilled)\b",
            r"^(?:the )?(?:job|step|operation) (?:has )?(?:timed out|exceeded the maximum execution time)\b",
        ),
        "Le journal indique un problème de ressources, de permissions ou de durée d’exécution.",
        "Comparez les ressources et les permissions de l’étape aux limites du runner.",
        "Consultez les événements du runner autour de la première erreur avant de relancer.",
    ),
    rule(
        "build_or_packaging",
        (
            r"^cmake error\b",
            r"^sphinx(?:\.errors\.sphinx\w+:| error:)",
            r"^(?:\S.*?:\d+(?::\d+)?:\s+)?fatal error:\s+\S",
            r"^(?:error:\s*)?(?:compilation terminated\.|could not compile\b|failed to build image\b)",
            r"^error:\s+command\s+.{1,160}\s+failed with exit (?:status|code)\b",
        ),
        "La compilation ou la construction d’un artefact a échoué.",
        "Repérez le premier message du compilateur ou de l’outil de build.",
        "Vérifiez les versions des outils et des dépendances système utilisées pendant cette étape.",
    ),
    rule(
        "test_failure",
        (
            r"^(?:failed|error)\s+\S+\.py(?:::|\s+-\s+)",
            r"^(?:fail|error):\s+test\w*\s+\(",
            r"^failed\s*\((?:failures|errors)=\d+",
            r"^E\s+assertionerror\b",
            r"^=+.{0,160}\b[1-9]\d*\s+(?:failed|errors?)\b",
            r"^fail\s+\S+\.[cm]?[jt]sx?(?:\s|$)",
            r"^make(?:\[\d+\])?: \*{3} \[[^\]]+: doctest\] error [1-9]\d*\b",
        ),
        "Au moins un test ou sa collecte a échoué.",
        "Relancez le premier test signalé avec le même environnement et les mêmes options que la CI.",
        "Examinez l’assertion ou l’erreur de collecte avant de corriger le code ou les données de test.",
    ),
    rule(
        "runtime_error",
        (r"^(?:E\s+)?(?:attribute|key|index|name|runtime|syntax|type|value|filenotfound)error:\s+\S",),
        "Une exception a interrompu l’exécution.",
        "Identifiez le premier appel du projet dans la trace de l’exception et les arguments transmis.",
        "Reproduisez cet appel avec les versions du langage et des dépendances du runner.",
    ),
)

UNKNOWN = rule(
    "unknown",
    (
        r"^(?:error|fatal):\s+\S",
        r"^process completed with exit code [1-9]\d*\b",
        r"^\S.{0,100}\bexited with (?:error )?code [1-9]\d*\b",
    ),
    "Les indices du journal sont insuffisants pour identifier la cause.",
    "Récupérez le journal de l’étape en échec avec ses premières lignes d’erreur.",
)

ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s+")
ERROR_ANNOTATION = re.compile(r"^(?:##\[error\]|::error(?: .*?)?::)\s*", re.IGNORECASE)
STREAM_PREFIX = re.compile(r"^(?:stdout|stderr):\s*", re.IGNORECASE)


def diagnose(log: str) -> Diagnosis:
    """Return a probable category, numbered evidence and follow-up checks."""
    rules = (*RULES, UNKNOWN)
    evidence: dict[str, list[Evidence]] = {rule.category: [] for rule in rules}
    for line_number, raw_line in enumerate(log.splitlines(), start=1):
        line = CONTROL_CHARS.sub("", ANSI_ESCAPE.sub("", raw_line)).strip()
        line = TIMESTAMP.sub("", line).strip()
        line = STREAM_PREFIX.sub("", line)
        annotation = ERROR_ANNOTATION.match(line)
        if annotation:
            line = line[annotation.end():]
        if not line or line.startswith(("+ ", "$ ", "##[", "::")):
            continue

        for candidate in rules:
            if candidate.pattern.search(line) or (candidate is UNKNOWN and annotation):
                samples = evidence[candidate.category]
                snippet = line if len(line) <= 300 else line[:299] + "…"
                if len(samples) < 3 and not any(sample["text"] == snippet for sample in samples):
                    samples.append({"line": line_number, "text": snippet})
                break

    primary = next((rule for rule in RULES if evidence[rule.category]), UNKNOWN)
    return {
        "category": primary.category,
        "summary": primary.summary,
        "evidence": evidence[primary.category],
        "next_steps": list(primary.next_steps),
    }
