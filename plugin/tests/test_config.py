"""Loading and validating scaffold.yaml, ontology.yaml, settings.yaml, config.yaml, .contextgraph.yaml."""

from __future__ import annotations

import pytest

from contextgraph import paths, templates
from contextgraph.config import ConfigError, load_global_config, load_graph_files, read_repo_file
from contextgraph.config.ontology import Ontology, split_view
from contextgraph.errors import Invalid
from contextgraph.model import StatementDraft
from helpers import ONTOLOGY, SCAFFOLD, edit, write_graph


def problems_of(graph: str = "northstar", **kwargs) -> list[str]:
    with pytest.raises(ConfigError) as caught:
        load_graph_files(graph, **kwargs)
    return [str(p) for p in caught.value.problems]


def one_problem(graph: str = "northstar", **kwargs) -> str:
    found = problems_of(graph, **kwargs)
    assert len(found) == 1, found
    return found[0]


# --- happy path ----------------------------------------------------------------


def test_valid_files_load(cg_home):
    write_graph(guide="Team guide.\n")
    files = load_graph_files("northstar")
    assert list(files.scaffold.nodes) == ["northstar", "initiatives", "decisions", "team", "glossary"]
    assert files.scaffold.nodes["team"].parent == "northstar"
    assert files.scaffold.nodes["northstar"].aliases == ("Northstar", "NSP")
    assert files.scaffold.nodes["northstar"].description == "Build and operate the Northstar order platform."
    epic = files.ontology.types["epic"]
    assert epic.parents == ("initiative",) and epic.anchor == ("initiatives",)
    assert epic.id_pattern == r"S\d+(\.\d+)*[A-Z]?"
    assert files.ontology.aspect("status").views == ("Jira", "Plan")
    assert files.ontology.aspect("OWNER").edge == "OWNED_BY"
    assert files.ontology.glossary_types == {"term"}
    assert files.settings.behavior.max_statements == 10
    assert files.guide == "Team guide."
    assert files.fingerprint and not files.warnings


def test_snapshot_round_trip(cg_home):
    write_graph(guide="Guide")
    files = load_graph_files("northstar")
    restored = type(files).from_snapshot(files.to_snapshot())
    assert restored.scaffold == files.scaffold
    assert restored.ontology.types == files.ontology.types
    assert restored.ontology.aspects == files.ontology.aspects
    assert restored.ontology.edges == files.ontology.edges
    assert restored.settings == files.settings and restored.guide == "Guide"


INDENTATION = "  Indentation:\n    description: Indentation style and width.\n    cardinality: single\n"


def test_an_aspect_may_say_what_its_statements_are_and_which_work_they_matter_to(cg_home):
    write_graph(ontology=ONTOLOGY.replace(INDENTATION, INDENTATION + "    kind: rule\n    activities: [code, test]\n"))
    ontology = load_graph_files("northstar").ontology
    indentation = ontology.aspect("indentation")
    assert (indentation.kind, indentation.activities) == ("rule", ("code", "test"))
    assert (ontology.aspect("Owner").kind, ontology.aspect("Owner").activities) == (None, ())
    assert Ontology.from_snapshot(ontology.to_snapshot()).aspects == ontology.aspects
    # A statement is what its aspect declares, whoever wrote it and whatever a model guessed ...
    guessed = StatementDraft(node="northstar", aspect="INDENTATION", value="tabs", text="Tabs.", kind="fact", activity="general")
    assert (ontology.kind_of(guessed), ontology.activities_of(guessed)) == ("rule", ("code", "test"))
    # ... and what it says itself where the aspect declares nothing, or is not declared at all.
    for aspect in ("Owner", "Cache Layer"):
        said = StatementDraft(node="northstar", aspect=aspect, value="x", text="x", kind="decision", activity="operations")
        assert (ontology.kind_of(said), ontology.activities_of(said)) == ("decision", ("operations",))


def test_a_snapshot_from_before_kind_and_activities_still_loads(cg_home):
    write_graph()
    snapshot = load_graph_files("northstar").ontology.to_snapshot()
    for aspect in snapshot["aspects"].values():
        del aspect["kind"], aspect["activities"]
    restored = Ontology.from_snapshot(snapshot).aspect("Indentation")
    assert (restored.kind, restored.activities, restored.cardinality) == (None, (), "single")


def test_kind_and_activities_come_from_the_fixed_vocabularies(cg_home):
    for declared, problem in (
        ("kind: law", "aspects.Indentation.kind: must be one of rule, decision, fact, preference (found 'law')"),
        ("kind: [rule]", "aspects.Indentation.kind: must be one of rule, decision, fact, preference (found ['rule'])"),
        (
            "activities: [code, coding]",
            "aspects.Indentation.activities[1]: must be one of code, test, versioning, operations, design, organization, general (found 'coding')",
        ),
        ("activities: code", "aspects.Indentation.activities: must be of type list, not text"),
        ("activities: []", "aspects.Indentation.activities: must not be empty"),
        ("activities: [code, test, code]", "aspects.Indentation.activities[2]: duplicate activity 'code'"),
    ):
        write_graph(ontology=ONTOLOGY.replace(INDENTATION, INDENTATION + f"    {declared}\n"))
        assert one_problem() == f"ontology.yaml:67: {problem}"


def test_fingerprint_changes_with_content(cg_home):
    folder = write_graph()
    first = load_graph_files("northstar").fingerprint
    assert load_graph_files("northstar").fingerprint == first
    edit(folder / "scaffold.yaml", "name: Northstar Platform", "name: Northstar")
    assert load_graph_files("northstar").fingerprint != first


def test_long_guide_is_a_warning_not_an_error(cg_home):
    write_graph(guide="x" * 5000)
    assert "guide.md has 5000 characters" in load_graph_files("northstar").warnings[0]


def test_lifecycle_synonyms_and_builtin_states(cg_home):
    write_graph()
    ontology = load_graph_files("northstar").ontology
    assert ontology.lifecycle_state("Closed") == "done"
    assert ontology.lifecycle_state("In Arbeit") == "in_progress"
    assert ontology.lifecycle_state("blocked") == "blocked"
    assert ontology.lifecycle_state("in_progress") == "in_progress"
    assert ontology.lifecycle_state("whatever") is None


def test_identifier_patterns(cg_home):
    write_graph()
    ontology = load_graph_files("northstar").ontology
    assert ontology.types_of_identifier("S2.1A") == ["epic"]
    assert ontology.types_of_identifier("I3") == ["initiative"]
    assert ontology.types_of_identifier("ADR-0040") == ["adr"]
    assert ontology.types_of_identifier("ADR-40") == []
    assert ontology.identifiers_in("Does S2.1A (see ADR-0040) block I3? Not XS2.1A.") == ["S2.1A", "ADR-0040", "I3"]


def test_split_view():
    assert split_view("Status (Jira)") == ("Status", "Jira")
    assert split_view("Status") == ("Status", "")
    assert split_view("  Naming ( Files ) ") == ("Naming", "Files")
    assert split_view("(odd)") == ("(odd)", "")


# --- rule 1: unknown fields are errors -----------------------------------------


def test_unknown_field_names_file_line_and_field(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "    scaffold_only: true\n  area:", "    scaffold_only: true\n    colour: blue\n  area:")
    assert one_problem() == "ontology.yaml:7: types.project.colour: unknown field"


def test_unknown_field_in_scaffold_and_settings(cg_home):
    folder = write_graph()
    edit(folder / "scaffold.yaml", "    type: project\n", "    type: project\n    owner: me\n")
    edit(folder / "settings.yaml", "capture: true", "capture: true\ncaptur: false")
    found = problems_of()
    assert "scaffold.yaml:6: nodes[0].owner: unknown field" in found
    assert "settings.yaml:4: captur: unknown field" in found


def test_wrong_types_and_enums(cg_home):
    folder = write_graph()
    edit(folder / "settings.yaml", "focus_mode: soft", "focus_mode: medium")
    edit(folder / "settings.yaml", "max_statements: 10", "max_statements: many")
    found = problems_of()
    assert "settings.yaml:5: focus_mode: must be one of soft, hard (found 'medium')" in found
    assert "settings.yaml:7: injection.max_statements: must be of type integer, not text" in found


def test_version_must_be_one(cg_home):
    folder = write_graph()
    edit(folder / "scaffold.yaml", "version: 1", "version: 2")
    assert one_problem() == "scaffold.yaml:1: version: must be 1 (found 2)"


def test_invalid_yaml_and_duplicate_keys(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "  area:\n    description: Organizing", "  area:\n    description: [Organizing")
    assert "ontology.yaml" in one_problem() and "invalid YAML" in one_problem()
    write_graph(ontology=ONTOLOGY.replace("  term:\n", "  person:\n", 1))
    assert one_problem().endswith("types.person: duplicate key")


def test_missing_files(cg_home):
    paths.graph_dir("empty").mkdir(parents=True)
    found = problems_of("empty")
    assert any(p.startswith("scaffold.yaml: file not found") for p in found)
    assert any(p.startswith("ontology.yaml: file not found") for p in found)


def test_missing_settings_means_defaults(cg_home):
    write_graph(settings=None)
    assert load_graph_files("northstar").settings.behavior.min_relevance == 0.35


# --- rule 2: references must resolve ------------------------------------------


def test_scaffold_type_must_exist(cg_home):
    folder = write_graph()
    edit(folder / "scaffold.yaml", "{id: team,        name: Team,        type: area}", "{id: team, name: Team, type: zone}")
    assert one_problem() == "scaffold.yaml:12: nodes[0].children[2].type: unknown type 'zone'"


def test_anchor_must_be_a_scaffold_id(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "anchor: [team]", "anchor: [staff]")
    assert one_problem() == "ontology.yaml:34: types.person.anchor[0]: unknown scaffold id 'staff'"


def test_parents_target_applies_to_and_edge_must_exist(cg_home):
    folder = write_graph()
    ontology = folder / "ontology.yaml"
    edit(ontology, "parents: [epic]", "parents: [saga]")
    edit(ontology, "target: [person]", "target: [human]")
    edit(ontology, "applies_to: [adr]", "applies_to: [record]")
    edit(ontology, "edge: AFFECTS", "edge: TOUCHES")
    found = problems_of()
    assert any("types.story.parents[0]: unknown type 'saga'" in p for p in found)
    assert any("aspects.Owner.target[0]: unknown type 'human'" in p for p in found)
    assert any("aspects.Affects.applies_to[0]: unknown type 'record'" in p for p in found)
    assert any("aspects.Affects.edge: unknown edge 'TOUCHES'" in p for p in found)
    assert len(found) == 4


def test_reference_aspect_needs_edge_and_target(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "    edge: OWNED_BY\n    target: [person]\n", "")
    found = problems_of()
    assert any("aspects.Owner: value_type 'reference' needs 'edge'" in p for p in found)
    assert any("aspects.Owner: value_type 'reference' needs 'target'" in p for p in found)


def test_edge_only_on_reference_aspects(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "    cardinality: multi\n    applies_to: [term]", "    cardinality: multi\n    edge: AFFECTS\n    applies_to: [term]")
    assert one_problem().endswith("aspects.Definition.edge: only allowed with value_type 'reference'")


# --- rule 3: every type has a place -------------------------------------------


def test_type_needs_scaffold_only_or_anchor(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "    description: A human working on the project.\n    anchor: [team]\n", "    description: A human working on the project.\n")
    assert one_problem() == "ontology.yaml:32: types.person: needs 'scaffold_only: true' or an 'anchor'"


def test_scaffold_only_type_cannot_have_anchor(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "    description: A whole endeavor.\n    scaffold_only: true", "    description: A whole endeavor.\n    scaffold_only: true\n    anchor: [team]")
    assert one_problem().endswith("types.project.anchor: a scaffold_only type cannot have an anchor")


# --- rule 4: scaffold children fit the parents of their type -------------------


def test_scaffold_child_must_fit_parents(cg_home):
    write_graph(
        scaffold=SCAFFOLD.replace(
            "{id: initiatives, name: Initiatives, type: area}",
            "{id: initiatives, name: Initiatives, type: area, children: [{id: s1, name: S1 Checkout, type: epic}]}",
        )
    )
    assert one_problem() == (
        "scaffold.yaml:10: nodes[0].children[0].children[0].type: "
        "type 'epic' must be below initiative, but 'initiatives' has type 'area'"
    )


def test_scaffold_child_with_fitting_parent_is_fine(cg_home):
    write_graph(
        scaffold=SCAFFOLD.replace(
            "{id: initiatives, name: Initiatives, type: area}",
            "{id: initiatives, name: Initiatives, type: area, children: [{id: i1, name: I1 Growth, type: initiative, children: [{id: s1, name: S1 Checkout, type: epic}]}]}",
        )
    )
    nodes = load_graph_files("northstar").scaffold.nodes
    assert (nodes["s1"].parent, nodes["i1"].parent, nodes["initiatives"].parent) == ("i1", "initiatives", "northstar")


# --- rule 5: descriptions are mandatory ----------------------------------------


def test_description_is_required_for_types_aspects_and_edges(cg_home):
    folder = write_graph()
    ontology = folder / "ontology.yaml"
    edit(ontology, "    description: A human working on the project.\n", "")
    edit(ontology, "    description: Meaning of a term.\n", "")
    edit(ontology, 'AFFECTS:  {description: "affects",     reverse: "is affected by"}', 'AFFECTS:  {reverse: "is affected by"}')
    found = problems_of()
    assert any("types.person: missing required field 'description'" in p for p in found)
    assert any("aspects.Definition: missing required field 'description'" in p for p in found)
    assert any("edges.AFFECTS: missing required field 'description'" in p for p in found)


def test_edge_needs_reverse_and_empty_description_is_rejected(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", 'OWNED_BY: {description: "is owned by", reverse: "owns"}', 'OWNED_BY: {description: ""}')
    found = problems_of()
    assert any("edges.OWNED_BY: missing required field 'reverse'" in p for p in found)
    assert any("edges.OWNED_BY.description: must not be empty" in p for p in found)


# --- rule 6: unique ids and names, valid patterns ------------------------------


def test_duplicate_scaffold_id(cg_home):
    write_graph(scaffold=SCAFFOLD.replace("id: glossary", "id: team"))
    assert one_problem() == "scaffold.yaml:13: nodes[0].children[3].id: duplicate id 'team'"


def test_invalid_scaffold_id_and_reserved_root(cg_home):
    write_graph(scaffold=SCAFFOLD.replace("id: glossary", "id: Glossary"))
    assert "nodes[0].children[3].id: 'Glossary' does not match" in one_problem()
    write_graph(scaffold=SCAFFOLD.replace("id: glossary", "id: global"))
    assert one_problem().endswith("'global' is reserved for the implicit root")


def test_aspect_names_are_unique_ignoring_case(cg_home):
    write_graph(ontology=ONTOLOGY.replace("  Deadline:\n", "  status:\n"))
    assert one_problem().endswith("aspects.status: duplicate aspect name (same as 'Status' ignoring case)")


def test_invalid_names(cg_home):
    write_graph(ontology=ONTOLOGY.replace("  person:\n", "  Person:\n"))
    assert "types.Person: invalid name 'Person'" in problems_of()[0]
    write_graph(ontology=ONTOLOGY.replace("  OWNED_BY: {", "  owned_by: {").replace("edge: OWNED_BY", "edge: owned_by"))
    assert any("edges.owned_by: invalid name 'owned_by'" in p for p in problems_of())
    write_graph(ontology=ONTOLOGY.replace("  Deadline:\n", "  Dead (line):\n"))
    assert any("invalid name 'Dead (line)'" in p for p in problems_of())


def test_id_pattern_must_be_a_valid_regex(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", '"ADR-\\\\d{4}"', '"ADR-(\\\\d{4}"')
    assert "types.adr.id_pattern: invalid regular expression" in one_problem()
    edit(folder / "ontology.yaml", '"ADR-(\\\\d{4}"', '"\\\\d*"')
    assert one_problem().endswith("types.adr.id_pattern: must not match the empty string")


def test_duplicate_views_and_ambiguous_lifecycle_synonym(cg_home):
    folder = write_graph()
    edit(folder / "ontology.yaml", "views: [Jira, Plan]", "views: [Jira, jira]")
    assert one_problem().endswith("aspects.Status.views[1]: duplicate view 'jira'")
    write_graph(ontology=ONTOLOGY.replace("in_progress: [in progress, in arbeit]", "in_progress: [in progress, closed]"))
    assert one_problem().endswith("lifecycle.in_progress[1]: 'closed' already means state 'done'")


def test_unknown_lifecycle_state_and_reserved_type(cg_home):
    write_graph(ontology=ONTOLOGY.replace("  done: [done", "  finished: [done"))
    assert one_problem().endswith("lifecycle.finished: unknown field")
    write_graph(ontology=ONTOLOGY.replace("  area:\n", "  global:\n"))
    assert any("'global' is reserved for the implicit root" in p for p in problems_of())


# --- config.yaml and precedence -------------------------------------------------


def test_global_config_defaults_when_missing(cg_home):
    config = load_global_config()
    assert config.provider == "auto"
    assert config.models_for("vertex").extract == "claude-haiku-5-5"


def test_global_config_values_and_defaults_block(cg_home):
    paths.config_file().write_text(
        "version: 1\nprovider: vertex\nvertex: {project: my-gcp, region: eu}\n"
        "models:\n  vertex: {extract: claude-haiku-5-5, check: claude-sonnet-5-5}\n"
        "defaults:\n  capture: false\n  injection: {max_statements: 6}\n",
        encoding="utf-8",
    )
    config = load_global_config()
    assert (config.provider, config.vertex_project, config.vertex_region) == ("vertex", "my-gcp", "eu")
    assert config.models_for("vertex").check == "claude-sonnet-5-5"
    assert config.models_for("subscription").check == "claude-haiku-5-5"
    write_graph(settings="version: 1\ninjection:\n  min_relevance: 0.5\n")
    behavior = load_graph_files("northstar").settings.behavior
    assert (behavior.capture, behavior.max_statements, behavior.min_relevance) == (False, 6, 0.5)


def test_settings_override_config_defaults(cg_home):
    paths.config_file().write_text("version: 1\ndefaults:\n  capture: false\n  focus_mode: hard\n", encoding="utf-8")
    write_graph(settings="version: 1\nprovider: subscription\ncapture: true\n")
    settings = load_graph_files("northstar").settings
    assert settings.provider == "subscription"
    assert (settings.behavior.capture, settings.behavior.focus_mode) == (True, "hard")


def test_model_aliases_are_rejected(cg_home):
    paths.config_file().write_text("version: 1\nmodels:\n  subscription: {extract: haiku}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_global_config()
    assert str(caught.value) == "config.yaml:3: models.subscription.extract: 'haiku' is an alias; use the full model id"


def test_invalid_global_config_is_an_error(cg_home):
    paths.config_file().write_text("version: 1\nprovider: bedrock\n", encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_global_config()
    assert "provider: must be one of auto, subscription, vertex" in str(caught.value)


# --- .contextgraph.yaml ----------------------------------------------------------


def test_repo_file_paths_win_over_graph_folder(cg_home, tmp_path):
    folder = write_graph(guide="graph guide")
    repo = tmp_path / "repo"
    (repo / "contextgraph").mkdir(parents=True)
    (repo / "contextgraph" / "scaffold.yaml").write_text(
        (folder / "scaffold.yaml").read_text().replace("Northstar Platform", "Northstar Shared"), encoding="utf-8"
    )
    (repo / "contextgraph" / "guide.md").write_text("repo guide", encoding="utf-8")
    (repo / ".contextgraph.yaml").write_text(
        "version: 1\ngraph: northstar\nfocus: s2-1a\nscaffold: contextgraph/scaffold.yaml\nguide: contextgraph/guide.md\n",
        encoding="utf-8",
    )
    found = paths.find_repo_file(repo / "contextgraph")
    assert found == (repo / ".contextgraph.yaml").resolve()
    repo_file, problems = read_repo_file(found)
    assert not problems and repo_file.graph == "northstar" and repo_file.focus == "s2-1a"
    assert repo_file.ontology is None
    files = load_graph_files("northstar", repo_file)
    assert files.scaffold.nodes["northstar"].name == "Northstar Shared"
    assert files.guide == "repo guide"
    assert files.sources["ontology"].endswith("graphs/northstar/ontology.yaml")


def test_repo_file_problems(cg_home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    file = repo / ".contextgraph.yaml"
    file.write_text("version: 1\ngraph: northstar\nscaffold: ../outside.yaml\nontology: missing.yaml\nfoo: 1\n", encoding="utf-8")
    _, problems = read_repo_file(file)
    found = [str(p) for p in problems]
    assert ".contextgraph.yaml:5: foo: unknown field" in found
    assert any("scaffold: '../outside.yaml' does not match" in p for p in found)
    file.write_text("version: 1\ngraph: northstar\nontology: missing.yaml\n", encoding="utf-8")
    _, problems = read_repo_file(file)
    assert [str(p) for p in problems] == [".contextgraph.yaml:3: ontology: file not found: missing.yaml"]
    file.write_text("version: 1\ngraph: 'bad name'\n", encoding="utf-8")
    _, problems = read_repo_file(file)
    assert "graph: 'bad name' does not match" in str(problems[0])


def test_find_repo_file_returns_none_without_file(tmp_path):
    assert paths.find_repo_file(tmp_path) is None
    assert paths.find_repo_file(None) is None


# --- templates -------------------------------------------------------------------


@pytest.mark.parametrize("template", templates.list_templates())
def test_every_template_is_valid(cg_home, template):
    written = templates.create_graph("My Project.v2".replace(" ", "-"), template)
    assert set(written) == set(templates.TEMPLATE_FILES)
    files = load_graph_files("My-Project.v2")
    root = files.scaffold.roots[0]
    assert root.id == "my-project-v2" and root.name == "My-Project.v2"
    assert not files.warnings
    for definition in files.ontology.creatable_types:
        assert definition.anchor, definition.id


def test_templates_exist_and_default_is_listed():
    assert templates.DEFAULT_TEMPLATE in templates.list_templates()
    assert {"software", "team", "minimal"} <= set(templates.list_templates())


def test_create_graph_never_overwrites(cg_home):
    templates.create_graph("demo")
    with pytest.raises(templates.GraphExists):
        templates.create_graph("demo")
    with pytest.raises(Invalid, match="unknown template"):
        templates.create_graph("other", "nope")
    with pytest.raises(Invalid, match="invalid graph name"):
        templates.create_graph("../evil")
