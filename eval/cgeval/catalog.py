"""Building material for synthetic worlds: aspects with value pools, and two disjoint themes.

A world is not tuned to the product's templates. Each theme brings its own
type names, identifier patterns, scaffold and a different selection of
aspects, so that nothing in the system can lean on particular names.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Roles a node type can play in a world. Themes give them their own type ids.
ROOT, UNIT, WORK1, WORK2, WORK3, PERSON, RECORD, TERM, TOOL = (
    "root", "unit", "work1", "work2", "work3", "person", "record", "term", "tool",
)  # fmt: skip


@dataclass(frozen=True)
class AspectSpec:
    name: str
    description: str
    cardinality: str  # single | multi
    activity: str
    kind: str  # rule | decision | fact | preference
    on: tuple[str, ...]  # roles it applies to
    values: tuple[str, ...] = ()
    value_type: str = "text"
    views: dict[str, tuple[str, ...]] = field(default_factory=dict)  # view -> value pool
    target: tuple[str, ...] = ()  # roles, for references
    edge: str = ""
    #: State of something (status, owner ...): a new value always replaces the old one.
    state: bool = False


def _a(name, description, cardinality, activity, kind, on, values=(), **more) -> AspectSpec:
    return AspectSpec(name, description, cardinality, activity, kind, tuple(on), tuple(values), **more)


CODE_PLACES = (ROOT, UNIT)

CATALOG: dict[str, AspectSpec] = {
    spec.name: spec
    for spec in [
        # --- how code is written -------------------------------------------------
        _a("Indentation", "Indentation style and width.", "single", "code", "rule", CODE_PLACES,
           ["2 spaces", "4 spaces", "tabs", "3 spaces"]),
        _a("Naming", "Naming convention; the view says for what.", "single", "code", "rule", CODE_PLACES,
           views={
               "Functions": ("snake_case", "camelCase", "PascalCase"),
               "Files": ("kebab-case", "snake_case", "lowercase without separators"),
               "Classes": ("PascalCase", "Pascal_Snake_Case", "camelCase"),
           }),
        _a("Formatter", "Code formatter that must be used.", "single", "code", "rule", CODE_PLACES,
           ["black", "ruff format", "yapf", "autopep8"]),
        _a("Linter", "Static checker that must pass.", "multi", "code", "rule", CODE_PLACES,
           ["ruff", "flake8", "pylint", "mypy", "pyright"]),
        _a("Line Length", "Maximum line length in characters.", "single", "code", "rule", CODE_PLACES,
           ["80", "88", "100", "120"], value_type="number"),
        _a("Typing", "Policy for type annotations.", "single", "code", "rule", CODE_PLACES,
           ["type hints on every public function", "type hints are optional", "strict typing checked with mypy"]),
        _a("Error Handling", "How errors are raised and handled.", "single", "code", "rule", CODE_PLACES,
           ["raise exceptions derived from AppError", "return Result objects instead of raising",
            "let exceptions propagate to the framework handler"]),
        _a("Logging", "How the code logs.", "single", "code", "rule", CODE_PLACES,
           ["structured JSON logs via structlog", "the standard logging module with INFO as default",
            "loguru with one sink per service"]),
        _a("Comment Language", "Natural language of comments and docstrings.", "single", "code", "rule", CODE_PLACES,
           ["English", "German", "French"]),
        _a("Docstring Style", "Format of docstrings.", "single", "code", "preference", CODE_PLACES,
           ["Google style", "NumPy style", "reStructuredText"]),
        _a("Forbidden Library", "Library that must not be used.", "multi", "code", "rule", CODE_PLACES,
           ["requests", "pandas", "pickle", "moment", "lodash", "jQuery"]),
        _a("Preferred Library", "Library to use for its purpose.", "multi", "code", "preference", CODE_PLACES,
           ["httpx", "pydantic", "attrs", "orjson", "polars"]),
        _a("Architecture", "Structural rule about layers and dependencies.", "multi", "code", "rule", CODE_PLACES,
           ["handlers never access the database directly", "domain code must not import framework modules",
            "all outbound calls go through the gateway layer", "no circular imports between packages"]),
        _a("Security", "Security rule to follow.", "multi", "code", "rule", CODE_PLACES,
           ["secrets are read only from the vault", "every input is validated at the boundary",
            "no personal data in logs"]),
        # --- testing ---------------------------------------------------------------
        _a("Test Framework", "Framework tests are written with.", "single", "test", "rule", CODE_PLACES,
           ["pytest", "unittest", "nose2"]),
        _a("Test Convention", "Rule for how tests are written.", "multi", "test", "rule", CODE_PLACES,
           ["test names start with test_should", "fixtures live in conftest.py", "no network access in unit tests",
            "one behaviour per test"]),
        _a("Coverage", "Required test coverage in percent.", "single", "test", "rule", CODE_PLACES,
           ["80", "85", "90", "95"], value_type="number"),
        # --- collaboration ---------------------------------------------------------
        _a("Commit Format", "Format of commit messages.", "single", "versioning", "rule", CODE_PLACES,
           ["Conventional Commits", "ticket id as prefix", "imperative subject under 50 characters"]),
        _a("Branch Scheme", "How branches are named and used.", "single", "versioning", "rule", CODE_PLACES,
           ["trunk-based with short-lived branches", "git flow", "feature/<ticket> branches off main"]),
        _a("Review Policy", "Rule for code review and merging.", "multi", "versioning", "rule", CODE_PLACES,
           ["two approvals before merge", "the author never merges their own pull request",
            "reviews happen within one working day"]),
        # --- operations ------------------------------------------------------------
        _a("Command", "Shell command for a routine job; the view says which.", "single", "operations", "rule", CODE_PLACES,
           views={
               "Build": ("make build", "just build", "npm run build"),
               "Test": ("make test", "just test", "tox"),
               "Deploy": ("make deploy", "./deploy.sh", "just ship"),
           }),
        _a("Release Process", "Rule for releasing and deploying.", "multi", "operations", "rule", CODE_PLACES,
           ["releases happen only on Tuesdays", "every release needs a changelog entry",
            "canary for 30 minutes before the full rollout"]),
        _a("Runtime", "Runtime or language version.", "single", "design", "fact", CODE_PLACES,
           ["Python 3.12", "Python 3.13", "Node 22", "Go 1.23"]),
        _a("Package Manager", "Tool that installs dependencies.", "single", "code", "rule", CODE_PLACES,
           ["uv", "pip", "poetry", "pnpm"]),
        # --- technology and facts about units ---------------------------------------
        _a("Language", "Programming language used.", "multi", "design", "fact", (UNIT,),
           ["Python", "TypeScript", "Go", "Rust"]),
        _a("Framework", "Framework the code is built on.", "multi", "design", "fact", (UNIT,),
           ["FastAPI", "Django", "Flask", "React", "Vue"]),
        _a("Database", "Database system used.", "single", "design", "decision", (UNIT,),
           ["PostgreSQL 16", "MySQL 8", "SQLite", "MongoDB 7"]),
        _a("Purpose", "What it is for, in one sentence.", "single", "general", "fact", (UNIT, TOOL),
           ["imports partner files every night", "serves the public API", "renders the customer dashboard",
            "schedules background jobs", "issues and validates access tokens", "builds monthly reports",
            "sends notifications to users", "indexes documents for search", "reconciles payments",
            "validates incoming messages"]),
        _a("Location", "Where it lives: path or repository.", "multi", "general", "fact", (UNIT,),
           ["services/", "packages/", "apps/", "libs/"]),
        _a("Known Issue", "Known problem or pitfall.", "multi", "general", "fact", (UNIT, TOOL),
           ["times out on files larger than 2 GB", "leaks file handles under load",
            "needs a restart after config changes", "returns stale data for up to a minute"]),
        # --- organization ----------------------------------------------------------
        _a("Owner", "Responsible person.", "single", "organization", "fact", (UNIT, WORK1, WORK2, WORK3),
           value_type="reference", target=(PERSON,), edge="OWNED_BY", state=True),
        _a("Depends On", "What it needs in order to work or to be finished.", "multi", "organization", "fact",
           (UNIT, WORK2), value_type="reference", target=(UNIT, WORK2), edge="DEPENDS_ON"),
        _a("Uses", "Tool it uses.", "multi", "design", "fact", (UNIT,),
           value_type="reference", target=(TOOL,), edge="USES"),
        _a("Status", "Lifecycle state.", "single", "organization", "fact", (WORK1, WORK2, WORK3, RECORD),
           ["planned", "in progress", "blocked", "done", "open"], value_type="status", state=True),
        _a("Priority", "Priority or urgency.", "single", "organization", "fact", (WORK2, WORK3),
           ["high", "medium", "low", "critical"], state=True),
        _a("Deadline", "Date by which it must be done.", "single", "organization", "fact", (WORK1, WORK2),
           ["2027-01-15", "2027-02-01", "2027-02-28", "2027-03-15", "2027-04-30"], value_type="date", state=True),
        _a("Effort", "Estimated effort.", "single", "organization", "fact", (WORK2, WORK3),
           ["3 days", "1 week", "2 weeks", "1 sprint"]),
        # --- records, people, terms --------------------------------------------------
        _a("Decision", "What was decided.", "multi", "design", "decision", (RECORD,),
           ["all services communicate over gRPC", "events are stored append-only", "the public API is versioned in the URL",
            "feature flags live in the config service", "batch jobs run in the scheduler only"]),
        _a("Rationale", "Why it was decided this way.", "multi", "design", "fact", (RECORD,),
           ["it keeps contracts explicit", "it makes audits possible", "clients can migrate at their own pace",
            "it avoids redeployments", "it keeps operations in one place"]),
        _a("Affects", "What a decision affects.", "multi", "design", "fact", (RECORD,),
           value_type="reference", target=(UNIT,), edge="AFFECTS"),
        _a("Role", "Role or speciality of a person.", "multi", "organization", "fact", (PERSON,),
           ["backend lead", "QA engineer", "product owner", "site reliability engineer", "UX designer",
            "data engineer", "engineering manager", "security champion"]),
        _a("Definition", "Meaning of a term.", "multi", "general", "fact", (TERM,)),
        _a("Working Agreement", "Rule for how the team works together.", "multi", "organization", "rule", (ROOT,),
           ["the daily standup is at 9:30", "no meetings on Friday afternoon", "decisions are written down as records"]),
    ]
}


@dataclass(frozen=True)
class Theme:
    """One fictional project: its names, its type ids and the aspects it knows."""

    key: str
    project: str
    project_aliases: tuple[str, ...]
    #: role -> (type id, description, id pattern or None)
    types: dict[str, tuple[str, str, str | None]]
    #: role -> scaffold area (id, name)
    areas: dict[str, tuple[str, str]]
    #: catalog name -> name in this world's ontology (to rename), for the aspects this world has
    aspects: dict[str, str]
    units: tuple[str, ...]
    subunits: tuple[tuple[str, str], ...]  # (name, parent unit)
    people: tuple[str, ...]
    tools: tuple[str, ...]
    work1: tuple[str, ...]
    work2: tuple[str, ...]  # titles; identifiers are generated
    work3: tuple[str, ...]
    records: tuple[str, ...]
    terms: tuple[tuple[str, str], ...]  # (term, definition)
    work2_id: str = "E-{n}"
    record_id: str = "ADR-{n:03d}"
    #: Possible first numbers; the seed picks one.
    work2_numbers: tuple[int, ...] = (101, 204, 310)
    record_numbers: tuple[int, ...] = (3, 7, 12)
    status_views: tuple[str, ...] = ()


def _same(*names: str) -> dict[str, str]:
    return {name: name for name in names}


LUMEN = Theme(
    key="lumen",
    project="Lumen Platform",
    project_aliases=("Lumen",),
    types={
        ROOT: ("project", "The project as a whole.", None),
        UNIT: ("component", "Part of the system with its own code: a service, package or app.", None),
        WORK1: ("initiative", "Strategic block of work made of several epics.", None),
        WORK2: ("epic", "Larger work package with an id like E-104; runs for weeks.", r"E-\d{3}"),
        WORK3: ("story", "Single ticket below an epic.", None),
        PERSON: ("person", "A human working on the project.", None),
        RECORD: ("adr", "Architecture decision record with an id like ADR-007.", r"ADR-\d{3}"),
        TERM: ("term", "Domain term or abbreviation with a meaning.", None),
        TOOL: ("tool", "External library, service or tool.", None),
    },
    areas={
        UNIT: ("components", "Components"),
        WORK1: ("work", "Work"),
        PERSON: ("team", "Team"),
        RECORD: ("decisions", "Decisions"),
        TERM: ("glossary", "Glossary"),
        TOOL: ("tools", "Tools"),
    },
    aspects={
        **_same(
            "Indentation", "Naming", "Formatter", "Linter", "Line Length", "Error Handling", "Logging",
            "Forbidden Library", "Preferred Library", "Architecture", "Test Framework", "Test Convention",
            "Commit Format", "Branch Scheme", "Review Policy", "Command", "Release Process", "Runtime",
            "Language", "Database", "Purpose", "Known Issue", "Owner", "Depends On", "Uses", "Status",
            "Priority", "Deadline", "Decision", "Rationale", "Affects", "Role", "Definition",
        ),
    },
    units=("Importer", "Billing API", "Web Client", "Scheduler", "Auth Service", "Report Engine"),
    subunits=(("CSV Parser", "Importer"), ("Invoice Renderer", "Billing API"), ("Token Cache", "Auth Service")),
    people=("Dana Whitfield", "Marek Nowak", "Priya Raman", "Jonas Keller", "Lucia Ferrand", "Tobias Engel"),
    tools=("Kafka", "Redis", "Sentry", "Terraform", "Grafana"),
    work1=("Partner Onboarding", "Self-Service Billing", "Platform Hardening"),
    work2=("Bulk upload", "Partner portal", "Usage metering", "Invoice export", "Secrets rotation", "Rate limiting"),
    work3=(
        "Column mapping dialog", "Upload progress bar", "Portal login page", "Metering backfill job",
        "Invoice PDF layout", "Tax line items", "Rotate signing keys", "Limit per API key",
    ),
    records=("Service communication", "Event storage", "API versioning", "Feature flags"),
    terms=(
        ("SLA", "service level agreement: the availability we promise to customers"),
        ("Tenant", "one customer organisation with its own data and users"),
        ("Dunning", "the process of reminding customers of unpaid invoices"),
        ("Backfill", "recomputing historical data after a change"),
        ("Idempotency key", "a client-supplied id that makes a request safe to repeat"),
    ),
    status_views=("Board", "Plan"),
)

HARBOR = Theme(
    key="harbor",
    project="Harbor Logistics Suite",
    project_aliases=("Harbor", "HLS"),
    types={
        ROOT: ("program", "The whole product suite.", None),
        UNIT: ("service", "A deployable part of the suite with its own repository.", None),
        WORK1: ("stream", "A long-running line of work that groups several packages.", None),
        WORK2: ("package", "Work package with an id like WP17; a few weeks of work.", r"WP\d{2}"),
        WORK3: ("ticket", "Single task inside a work package.", None),
        PERSON: ("member", "A person on the team.", None),
        RECORD: ("rfc", "Accepted or pending request for comments with an id like RFC-12.", r"RFC-\d{2}"),
        TERM: ("concept", "Term of the logistics domain with its meaning.", None),
        TOOL: ("vendor", "Third-party product or library the suite relies on.", None),
    },
    areas={
        UNIT: ("services", "Services"),
        WORK1: ("delivery", "Delivery"),
        PERSON: ("people", "People"),
        RECORD: ("rfcs", "RFCs"),
        TERM: ("concepts", "Concepts"),
        TOOL: ("vendors", "Vendors"),
    },
    aspects={
        **_same(
            "Naming", "Line Length", "Typing", "Error Handling", "Comment Language", "Forbidden Library",
            "Architecture", "Security", "Test Framework", "Coverage", "Review Policy", "Command",
            "Release Process", "Package Manager", "Framework", "Database", "Purpose", "Location", "Owner",
            "Depends On", "Uses", "Status", "Priority", "Deadline", "Effort", "Decision", "Rationale",
            "Affects", "Role", "Definition", "Working Agreement",
        ),
        "Indentation": "Indent Style",
        "Docstring Style": "Docstring Format",
        "Commit Format": "Commit Convention",
        "Linter": "Static Check",
    },
    units=("Tracking Service", "Route Planner", "Driver App", "Warehouse Gateway", "Customs Engine", "Rate Calculator"),
    subunits=(("Geofence Module", "Tracking Service"), ("Offline Sync", "Driver App"), ("Tariff Loader", "Customs Engine")),
    people=("Amara Okafor", "Henrik Solberg", "Mei Tanaka", "Rafael Duarte", "Sofia Lindqvist", "Yusuf Demir"),
    tools=("RabbitMQ", "Mapbox", "Datadog", "Keycloak", "Snowflake"),
    work1=("Cross-border Shipping", "Driver Experience", "Cost Transparency"),
    work2=("Customs declarations", "Proof of delivery", "Live ETA", "Fuel surcharge", "Route replanning", "Dock scheduling"),
    work3=(
        "Declaration form validation", "Signature capture", "ETA push notification", "Surcharge table import",
        "Replan on road closure", "Dock slot calendar", "HS code lookup", "Photo upload retry",
    ),
    records=("Message broker", "Offline storage", "Tariff data source", "Tenant isolation"),
    terms=(
        ("ETA", "estimated time of arrival of a shipment at its next stop"),
        ("POD", "proof of delivery: the signed confirmation that goods were handed over"),
        ("HS code", "harmonised system code that classifies goods for customs"),
        ("Demurrage", "a fee for containers that stay at the terminal beyond the free period"),
        ("Cross-docking", "moving goods from inbound to outbound trucks without storing them"),
    ),
    work2_id="WP{n}",
    record_id="RFC-{n}",
    work2_numbers=(11, 23, 40),
    record_numbers=(11, 24, 37),
    status_views=("Tracker",),
)

THEMES = {theme.key: theme for theme in (LUMEN, HARBOR)}
