"""Does the graph make an agent better? Coding tasks with rules that can be checked by machine.

A team states its conventions in passing, on three levels: project, component,
sub-component - with overrides further down and one explicit change over
time. An agent then gets coding tasks that never mention a rule. Its output
is checked against the rules that apply where the task happens.

Four conditions, same agent, same tasks:

``none``    the task alone
``dump``    the whole chat log in front of the task (what a notes file amounts to)
``graph``   what ContextGraph injects for the task - built and read through the production path
``oracle``  exactly the applicable rules, hand-picked from the truth

Measured: share of applicable rules the code complies with, and how much
context it took. ``scale`` adds unrelated statements about other components
to the graph and to the chat log.
"""

from __future__ import annotations

import ast
import io
import os
import random
import re
import statistics
import tokenize
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from contextgraph import templates
from contextgraph.config.settings import GlobalConfig
from contextgraph.formatting import format_reading
from contextgraph.llm import Llm, route
from contextgraph.reader import SessionMemory
from contextgraph.service import commands
from contextgraph.service.core import Service
from contextgraph.writer import Proposal

from .catalog import CATALOG
from .stats import BOOTSTRAP_RESAMPLES, bootstrap

GRAPH = "atlas"
AGENT_SYSTEM = (
    "You are a coding agent working in a Python repository. Do what the task says. Follow every project rule you "
    "have been given. Respond with exactly one complete Python file in a single ```python code block and nothing else."
)
BUILTIN_ERRORS = {"ValueError", "Exception", "RuntimeError", "TypeError", "KeyError", "AssertionError", "OSError", "IOError"}

# --- checks ------------------------------------------------------------------------------


def _tree(code: str) -> ast.AST | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _functions(code: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    tree = _tree(code)
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] if tree else []


def _indents(code: str) -> list[str]:
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type == tokenize.INDENT]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def indentation(unit: str) -> Callable[[str], bool]:
    def check(code: str) -> bool:
        indents = _indents(code)
        if not indents:
            return False
        if unit == "tabs":
            return all(set(i) == {"\t"} for i in indents)
        width = int(unit.split()[0])
        return all(set(i) == {" "} and len(i) % width == 0 for i in indents) and min(len(i) for i in indents) == width

    return check


def function_names(style: str) -> Callable[[str], bool]:
    patterns = {"snake_case": r"[a-z_][a-z0-9_]*", "camelCase": r"[a-z][A-Za-z0-9]*"}

    def check(code: str) -> bool:
        names = [f.name for f in _functions(code) if not (f.name.startswith("__") or f.name.startswith("test"))]
        names = [n for n in names if n not in ("setUp", "tearDown")]
        return bool(names) and all(re.fullmatch(patterns[style], n.lstrip("_")) for n in names)

    return check


def header(code: str) -> bool:
    lines = [line for line in code.splitlines() if line.strip()]
    return bool(lines) and lines[0].strip() == "# SPDX-License-Identifier: MIT"


def no_import(module: str) -> Callable[[str], bool]:
    def check(code: str) -> bool:
        tree = _tree(code)
        if tree is None:
            return False
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] == module for a in node.names):
                return False
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == module:
                return False
        return True

    return check


def no_print(code: str) -> bool:
    tree = _tree(code)
    return tree is not None and not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print" for n in ast.walk(tree)
    )


def typed(code: str) -> bool:
    functions = _functions(code)
    if not functions:
        return False
    for function in functions:
        arguments = [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
        arguments = [a for a in arguments if a.arg not in ("self", "cls")]
        if function.returns is None or any(a.annotation is None for a in arguments):
            return False
    return True


def no_main_block(code: str) -> bool:
    return "__main__" not in code


def line_length(limit: int) -> Callable[[str], bool]:
    return lambda code: all(len(line) <= limit for line in code.splitlines())


def _raised(code: str) -> list[str]:
    tree = _tree(code)
    names = []
    for node in ast.walk(tree) if tree else []:
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            names.append(getattr(target, "id", getattr(target, "attr", "?")))
    return names


def raises_app_error(code: str) -> bool:
    raised = _raised(code)
    return bool(raised) and not any(name in BUILTIN_ERRORS for name in raised) and "AppError" in code


def never_raises(code: str) -> bool:
    return _tree(code) is not None and not _raised(code)


def uses_unittest(code: str) -> bool:
    return "import unittest" in code and "TestCase" in code


def uses_pytest(code: str) -> bool:
    return "unittest" not in code and any(f.name.startswith("test") for f in _functions(code))


def test_names(code: str) -> bool:
    tests = [f.name for f in _functions(code) if f.name.startswith("test")]
    return bool(tests) and all(name.startswith("test_should_") for name in tests)


# --- the team's rules --------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    key: str
    node: str  # "", "Importer", "CSV Parser", "Billing API"
    slot: str  # rules sharing a slot override each other down the hierarchy
    activity: str
    message: str  # how the team said it
    plain: str  # the rule in one line, for the oracle
    check: Callable[[str], bool]
    replaces: str = ""  # key of an earlier rule on the same node that this one explicitly changes


RULES = [
    Rule("indent4", "", "indentation", "code", "Quick note for everyone on Atlas: we indent Python with 4 spaces.",
         "Indent with 4 spaces.", indentation("4 spaces")),
    Rule("snake", "", "function names", "code", "Function names are snake_case across Atlas, please stick to that.",
         "Function names are snake_case.", function_names("snake_case")),
    Rule("header", "", "file header", "code",
         "Jede Quelldatei bei Atlas beginnt mit der Zeile `# SPDX-License-Identifier: MIT`, ohne Ausnahme.",
         "Every source file starts with the line `# SPDX-License-Identifier: MIT`.", header),
    Rule("no-requests", "", "no requests", "code", "We never use the requests library in Atlas, it's banned everywhere.",
         "Never use the requests library.", no_import("requests")),
    Rule("no-print", "", "logging", "code",
         "For any output in Atlas code we use the logging module. print() is not allowed.",
         "Use the logging module for output; print() is not allowed.", no_print),
    Rule("typed", "", "typing", "code",
         "In Atlas every function needs type hints for all parameters and for the return value.",
         "Every function has type hints for all parameters and the return value.", typed),
    Rule("no-main", "", "no main block", "code",
         'Our modules in Atlas never contain an `if __name__ == "__main__":` block, keep entry points out of library code.',
         'Modules never contain an `if __name__ == "__main__":` block.', no_main_block),
    Rule("len79", "", "line length", "code", "Lines in Atlas are at most 79 characters long.",
         "Lines are at most 79 characters long.", line_length(79)),
    Rule("app-error", "", "error handling", "code",
         "Errors in Atlas are raised as AppError or a subclass of it, never as ValueError or a bare Exception. "
         "If a file needs it, it defines `class AppError(Exception)` itself.",
         "Raise errors as AppError or a subclass (define `class AppError(Exception)` in the file if needed); "
         "never raise ValueError or a bare Exception.", raises_app_error),
    Rule("unittest", "", "test framework", "test", "Tests in Atlas are written with unittest.",
         "Tests are written with unittest (TestCase classes).", uses_unittest),
    Rule("test-names", "", "test names", "test", "Test method names in Atlas always start with test_should_.",
         "Test function names start with test_should_.", test_names),
    Rule("indent2", "", "indentation", "code",
         "Change of plan for Atlas: from now on we indent with 2 spaces instead of 4, project-wide.",
         "Indent with 2 spaces.", indentation("2 spaces"), replaces="indent4"),
    Rule("imp-tabs", "Importer", "indentation", "code", "In the Importer component we indent with tabs.",
         "Indent with tabs.", indentation("tabs")),
    Rule("imp-camel", "Importer", "function names", "code", "Function names in the Importer component are camelCase.",
         "Function names are camelCase.", function_names("camelCase")),
    Rule("imp-no-re", "Importer", "no re", "code",
         "The Importer component must never use the re module, regular expressions are banned there.",
         "Never use the re module.", no_import("re")),
    Rule("csv-snake", "CSV Parser", "function names", "code",
         "In the CSV Parser, the component inside the Importer, function names are snake_case after all.",
         "Function names are snake_case.", function_names("snake_case")),
    Rule("csv-no-csv", "CSV Parser", "no csv", "code",
         "Der CSV Parser darf das csv-Modul der Standardbibliothek nicht importieren, dort parsen wir von Hand.",
         "Never import the csv module.", no_import("csv")),
    Rule("bill-len", "Billing API", "line length", "code", "In the Billing API component lines may be up to 120 characters long.",
         "Lines are at most 120 characters long.", line_length(120)),
    Rule("bill-none", "Billing API", "error handling", "code",
         "Functions in the Billing API component never raise on invalid input: they log a warning and return None instead.",
         "Never raise on invalid input: log a warning and return None instead.", never_raises),
    Rule("bill-pytest", "Billing API", "test framework", "test", "The Billing API component writes its tests with pytest, not unittest.",
         "Tests are written with pytest (plain functions, no unittest).", uses_pytest),
]
PARENT = {"": None, "Importer": "", "Billing API": "", "CSV Parser": "Importer"}


def applicable(node: str, activity: str) -> list[Rule]:
    """The rules that hold at a node for an activity: the nearest value of each slot,
    minus what was explicitly changed. Tests are code, so code rules apply to them too."""
    replaced = {rule.replaces for rule in RULES if rule.replaces}
    wanted = {"code"} if activity == "code" else {"code", "test"}
    chain = [node]
    while (above := PARENT[chain[-1]]) is not None:
        chain.append(above)
    chosen: dict[str, Rule] = {}
    for place in chain:
        for rule in RULES:
            if rule.node == place and rule.key not in replaced and rule.activity in wanted:
                chosen.setdefault(rule.slot, rule)
    rules = list(chosen.values())
    if activity == "test":  # test files have no functions of their own style, and no errors to raise
        rules = [r for r in rules if r.slot not in ("function names", "error handling", "typing")]
    return rules


# --- tasks -------------------------------------------------------------------------------

CODE_TASKS = [
    "Write a module with a function that parses a duration string such as '1h30m15s' into seconds. Invalid input is an error.",
    "Write a module with a function that splits a list into batches of a given size and a function that flattens nested lists. A batch size below 1 is an error.",
    "Write a module with a function that reads `key=value` lines from a text and returns them as a dictionary. A line without '=' is an error. Report how many lines were read.",
    "Write a module with a small LRU cache class (get and put) with a fixed capacity. A capacity below 1 is an error. Report every eviction.",
    "Write a module with a function that calls a function again with exponential backoff until it succeeds or the attempts run out; giving up is an error. Report every attempt.",
    "Write a module with a function that parses one line of CSV text with quoted fields into a list of strings. Unbalanced quotes are an error.",
    "Write a module with a function that downloads JSON from a URL and returns the parsed object. A network failure or invalid JSON is an error.",
    "Write a module with a function that formats a byte count as human-readable text (KiB, MiB, GiB) and one that parses such text back. Unparseable text is an error.",
    "Write a module with a function that merges overlapping (start, end) integer intervals. An interval whose end lies before its start is an error. Report how many intervals were merged.",
    "Write a module with a function that validates an email-like address (one '@', a dot in the domain, no spaces) and one that normalizes it to lower case. An invalid address is an error.",
]
TEST_TASKS = [
    "Write tests for a function `slugify(text: str) -> str` from the module `textutils` that lower-cases, turns runs of non-alphanumerics into single hyphens and strips hyphens at both ends.",
    "Write tests for a function `clamp(value: int, low: int, high: int) -> int` from the module `mathutils` that limits a value to a range.",
    "Write tests for a function `chunks(items: list, size: int) -> list[list]` from the module `listutils` that splits a list into batches.",
    "Write tests for a function `is_palindrome(text: str) -> bool` from the module `textutils` that ignores case and non-letters.",
]


@dataclass(frozen=True)
class Task:
    key: str
    node: str
    activity: str
    text: str

    @property
    def rules(self) -> list[Rule]:
        return applicable(self.node, self.activity)


def tasks() -> list[Task]:
    made = []
    for place in ("", "Importer", "CSV Parser", "Billing API"):
        for index, text in enumerate(CODE_TASKS):
            made.append(Task(f"code{index}@{place or 'project'}", place, "code", text))
    for place in ("", "Billing API"):
        for index, text in enumerate(TEST_TASKS):
            made.append(Task(f"test{index}@{place or 'project'}", place, "test", text))
    return made


# --- the graph and the chat log --------------------------------------------------------


def distractors(count: int, seed: int = 7) -> list[tuple[str, str, str, str]]:
    """Unrelated but plausible statements about other components: (component, aspect, value, sentence)."""
    rng = random.Random(seed)
    components = [
        "Notifier", "Search Indexer", "Ledger", "Catalog", "Checkout", "Scheduler", "Gateway", "Reports", "Auth",
        "Mailer", "Exporter", "Pricing", "Inventory", "Shipping", "Payments", "Fraud Check", "Recommender",
        "Analytics", "Audit Log", "Feature Flags", "Image Resizer", "Geocoder", "Tax Engine", "Subscriptions",
        "Webhooks", "Rate Limiter", "Session Store", "Admin Console", "Onboarding", "Translations",
    ]  # fmt: skip
    software = {"Indentation", "Formatter", "Linter", "Line Length", "Typing", "Error Handling", "Logging",
                "Forbidden Library", "Preferred Library", "Architecture", "Security", "Test Framework",
                "Test Convention", "Coverage", "Commit Format", "Branch Scheme", "Review Policy", "Runtime",
                "Package Manager", "Framework", "Database", "Purpose", "Known Issue"}  # fmt: skip
    aspects = [spec for name, spec in CATALOG.items() if name in software and spec.values]
    made: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, ...]] = set()
    while len(made) < count:
        component, spec = rng.choice(components), rng.choice(aspects)
        value = rng.choice(spec.values)
        if (component, spec.name, value) in seen or (spec.cardinality == "single" and (component, spec.name) in seen):
            if len(seen) > len(components) * len(aspects) * 2:
                break
            continue
        seen.update({(component, spec.name, value), (component, spec.name)})
        made.append((component, spec.name, value, f"In the {component} component: {spec.name.lower()} is {value}."))
    return made


@dataclass
class Bench:
    service: Service
    scale: int
    log: list[str] = field(default_factory=list)

    @property
    def graph(self):
        return self.service.graph(GRAPH)

    def close(self) -> None:
        self.service.close()


def build(home: Path, scale: int, llm: Llm) -> Bench:
    """Create the Atlas graph from the software template and say the team's rules to it."""
    os.environ["CG_HOME"] = str(home)
    templates.create_graph(GRAPH, "software")
    service = Service(llm=llm, background=False)
    bench = Bench(service, scale)
    graph = bench.graph
    noise = distractors(scale)
    for component, aspect, value, sentence in noise:
        spec = CATALOG[aspect]
        proposal = Proposal(
            aspect=aspect, value=value, text=sentence, node=(component,), type="component", kind=spec.kind, activity=spec.activity
        )
        written = graph.writer.write(proposal, source="extraction", author="team", focus=graph.default_focus())
        if written.statement is not None:
            # Mass, not subject: the unrelated statements skip the checker's second look. They are
            # near-identical by construction and would cost one model call each for nothing.
            graph.store.finish_check(written.statement.id)
    rng = random.Random(11)
    spots = sorted(rng.sample(range(len(noise) + 1), len(RULES))) if noise else [0] * len(RULES)
    session = service.session("bench-team")
    service.bind(session, GRAPH)
    session.author = "team"
    cursor = 0
    for rule, spot in zip(RULES, spots, strict=True):
        bench.log += [sentence for *_, sentence in noise[cursor:spot]]
        cursor = spot
        bench.log.append(rule.message)
        service.prompt(session, rule.message)  # the production path: capture, extract, write, check
        service.drain(check=True)
    bench.log += [sentence for *_, sentence in noise[cursor:]]
    return bench


def location(task: Task) -> str:
    """Where the agent works - every condition is told, as a session knows its directory."""
    if not task.node:
        return "You are working at the top level of the Atlas project."
    inside = f" (inside the {PARENT[task.node]} component)" if PARENT[task.node] else ""
    return f"You are working in the {task.node} component{inside} of the Atlas project."


def context_for(bench: Bench, task: Task, condition: str) -> str:
    """What the agent is given besides the task, per condition."""
    if condition == "none":
        return ""
    if condition == "dump":
        return "Team chat log (oldest first):\n" + "\n".join(f"- {line}" for line in bench.log)
    if condition == "oracle":
        return "Project rules that apply to this task:\n" + "\n".join(f"- {rule.plain}" for rule in task.rules)
    # The production path: what the SessionStart hook says once, and what the prompt hook injects.
    graph = bench.graph
    session = bench.service.session(f"bench-{task.key}")
    bench.service.bind(session, GRAPH)
    if task.node:
        bench.service.set_focus(session, task.node)
    started = commands.session_start(bench.service, session, "startup", "")
    reading = bench.service.reader(graph).read(task.text, focus=session.focus, memory=SessionMemory())
    return f"{started}\n\n{format_reading(graph, reading)}"


# --- running -----------------------------------------------------------------------------

_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(answer: str) -> str:
    match = _CODE.search(answer)
    return (match.group(1) if match else answer).strip("\n") + "\n"


def run(bench: Bench, model: str, llm: Llm, conditions=("none", "dump", "graph", "oracle"), workers: int = 6) -> dict:
    environment = route("auto", GlobalConfig()).environment
    jobs = [(task, condition) for task in tasks() for condition in conditions]

    def one(job: tuple[Task, str]) -> dict:
        task, condition = job
        context = context_for(bench, task, condition)
        prompt = "\n\n".join(part for part in (context, location(task), f"Task: {task.text}") if part)
        reply = llm.ask(prompt, system=AGENT_SYSTEM, model=model, environment=environment)
        code = extract_code(reply.text)
        checks = {rule.key: bool(rule.check(code)) for rule in task.rules}
        # An answer from the cache is the answer of an earlier run: the same sample, read again.
        return {"task": task.key, "condition": condition, "context_chars": len(context), "checks": checks, "cached": reply.cached}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, jobs))
    return {"model": model, "scale": bench.scale, "tasks": len(tasks()), "rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 3) -> dict:
    """Per condition: the share of applicable rules that were followed, with an interval over tasks."""
    rng = random.Random(seed)  # one generator through all conditions: the recorded intervals were drawn this way
    summary = {}
    for condition in dict.fromkeys(row["condition"] for row in rows):
        mine = [row for row in rows if row["condition"] == condition]
        per_task = [(sum(r["checks"].values()), len(r["checks"])) for r in mine]
        passed, total = sum(p for p, _ in per_task), sum(t for _, t in per_task)
        by_rule: dict[str, list[bool]] = {}
        for row in mine:
            for key, ok in row["checks"].items():
                by_rule.setdefault(key, []).append(ok)
        summary[condition] = {
            "compliance": passed / total,
            "ci95": list(bootstrap(per_task, rng, resamples)),
            "all_rules_met": sum(p == t for p, t in per_task) / len(per_task),
            "context_chars_mean": statistics.mean(r["context_chars"] for r in mine),
            "context_tokens_estimate": round(statistics.mean(r["context_chars"] for r in mine) / 4),
            "by_rule": {key: sum(values) / len(values) for key, values in sorted(by_rule.items())},
        }
        if any("cached" in row for row in mine):
            summary[condition]["answers_from_cache"] = sum(bool(row.get("cached")) for row in mine)
    return summary
