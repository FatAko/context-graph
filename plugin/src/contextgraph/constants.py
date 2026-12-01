"""Everything that is fixed in code and deliberately not configurable.

Kinds, modalities, activities, statuses, sources and lifecycle states live here
and nowhere else, so that making them configurable later touches one module.
"""

from __future__ import annotations

from typing import Final

ROOT_ID: Final = "global"
ROOT_TYPE: Final = "global"
ROOT_NAME: Final = "Global"

# --- statements ------------------------------------------------------------

KINDS: Final = ("rule", "decision", "fact", "preference")
DEFAULT_KIND: Final = "fact"
#: Kinds that tell an agent how to work. They are routed to work orders.
NORMATIVE_KINDS: Final = frozenset({"rule", "decision", "preference"})

MODALITIES: Final = ("valid", "proposed", "open")
DEFAULT_MODALITY: Final = "valid"

STATUS_ACTIVE: Final = "active"
STATUS_SUPERSEDED: Final = "superseded"
STATUS_REJECTED: Final = "rejected"
STATUS_MERGED: Final = "merged"
STATUSES: Final = (STATUS_ACTIVE, STATUS_SUPERSEDED, STATUS_REJECTED, STATUS_MERGED)

POLARITIES: Final = ("+", "-")

CARDINALITIES: Final = ("single", "multi")
VALUE_TYPES: Final = ("text", "number", "date", "status", "reference")

# --- sources ---------------------------------------------------------------

SOURCE_HUMAN: Final = "human"
SOURCE_AGENT: Final = "agent"
SOURCE_EXTRACTION: Final = "extraction"
SOURCES: Final = (SOURCE_HUMAN, SOURCE_AGENT, SOURCE_EXTRACTION)

#: Multiplicative ranking weight per source. Never a hard filter.
SOURCE_WEIGHT: Final = {SOURCE_HUMAN: 1.0, SOURCE_AGENT: 0.85, SOURCE_EXTRACTION: 0.75}

# --- activities ------------------------------------------------------------

ACTIVITY_GENERAL: Final = "general"

#: activity -> (description, word stems that signal it, example work orders).
#: Stems and examples are bilingual on purpose: prompts arrive in any language.
ACTIVITIES: Final[dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]]] = {
    "code": (
        "Writing and changing source code",
        (
            "implement", "program", "refactor", "function", "class", "method", "endpoint", "feature",
            "bugfix", "code", "script", "module", "parser", "handler",
            "implementier", "programmier", "refaktor", "funktion", "klasse", "methode", "endpunkt",
            "baue", "einbau", "erweiter", "umbau", "skript", "modul",
        ),
        (
            "Implement a new function", "Build a new class", "Refactor this module",
            "Add an API endpoint", "Fix a bug in the code",
            "Implementiere eine Funktion", "Baue eine neue Klasse", "Behebe den Fehler im Code",
        ),
    ),
    "test": (
        "Writing and running tests",
        ("test", "coverage", "mock", "e2e", "assert", "fixture", "abdeckung"),
        (
            "Write unit tests for this", "Add test coverage", "Run the test suite",
            "Schreibe Tests dafür", "Ergänze Unit-Tests", "Lass die Testsuite laufen",
        ),
    ),
    "versioning": (
        "Commits, branches, reviews, and merges",
        ("commit", "branch", "merge", "rebase", "pull request", "pull-request", "review", "push", "changelog"),
        (
            "Commit these changes", "Create a feature branch", "Open a pull request", "Merge into main",
            "Committe die Änderungen", "Erstelle einen Branch", "Mach einen Pull Request auf",
        ),
    ),
    "operations": (
        "Deployment, operations, and monitoring",
        (
            "deploy", "rollout", "release", "production", "pipeline", "monitor", "alert", "incident",
            "ausroll", "produktiv", "produktion", "überwach", "ueberwach", "betrieb",
        ),
        (
            "Deploy the new release", "Configure the CI pipeline", "Monitor the production service",
            "Rolle die neue Version aus", "Überwache den Dienst",
        ),
    ),
    "design": (
        "Architecture and technology selection",
        (
            "architecture", "design", "data model", "concept", "schema", "technology",
            "architektur", "entwurf", "entwirf", "datenmodell", "konzept", "technologie",
        ),
        (
            "Which technology should we pick", "Design the system architecture", "Plan the data model",
            "Welche Technik nehmen wir dafür", "Entwirf die Architektur", "Plane das Datenmodell",
        ),
    ),
    "organization": (
        "Planning, ownership, schedules, and collaboration",
        (
            "owner", "responsible", "assignee", "deadline", "sprint", "priority", "meeting", "schedule",
            "roadmap", "zuständig", "zustaendig", "frist", "termin", "priorität", "prioritaet",
        ),
        (
            "Who owns this task", "When is the deadline", "What is the current status", "Plan the next sprint",
            "Wer ist dafür zuständig", "Bis wann muss das fertig sein", "Plane den Sprint",
        ),
    ),
    ACTIVITY_GENERAL: ("Everything else", (), ()),
}
ACTIVITY_NAMES: Final = tuple(ACTIVITIES)

# --- lifecycle -------------------------------------------------------------

#: Built-in lifecycle states. ``ontology.yaml`` may add synonyms per state, never new states.
LIFECYCLE_STATES: Final = ("new", "planned", "open", "in_progress", "blocked", "done", "rejected")

# --- conflicts -------------------------------------------------------------

CONFLICT_CONTRADICTION: Final = "contradiction"
CONFLICT_SUPERSESSION: Final = "supersession"
CONFLICT_KINDS: Final = (CONFLICT_CONTRADICTION, CONFLICT_SUPERSESSION)

# --- limits ----------------------------------------------------------------

#: Prompts shorter than this are never captured for extraction.
CAPTURE_MIN_CHARS: Final = 12
#: Longer prompts are truncated before extraction (pasted logs, diffs ...).
CAPTURE_MAX_CHARS: Final = 6000

#: Documents are split at headings into sections of at most this many characters.
SECTION_MAX_CHARS: Final = 1500

#: Checker: semantic neighbours per new statement and the similarity they need.
CHECK_NEIGHBORS: Final = 5
CHECK_MIN_SIMILARITY: Final = 0.75

#: ``cg_neighborhood``: maximum depth and the fan-out above which a node is not expanded.
NEIGHBORHOOD_MAX_DEPTH: Final = 3
NEIGHBORHOOD_MAX_FANOUT: Final = 25

#: Reciprocal Rank Fusion constant and the depth of each ranked list.
RRF_K: Final = 60
RANK_DEPTH: Final = 40

EMBEDDING_DIM: Final = 384
EMBEDDING_MODEL: Final = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

#: Hook output above 10,000 characters is replaced by a file reference in Claude Code.
INJECTION_HARD_LIMIT_CHARS: Final = 9000

#: Store metadata: set while some active statements or sections have no vector yet.
META_VECTORS_INCOMPLETE: Final = "vectors_incomplete"
