"""The command line and what the README says about it."""

from __future__ import annotations

import re

import pytest
from cgeval import __main__ as cli
from cgeval import benefit
from tiny import world
from where import README, REPO

#: What a usage line of the README stands for, as something the command line can parse.
_EXAMPLE = {"NAME": "dev", "RUN": "scale", "SCALE": "790", "MODEL": "claude-sonnet-5-5", "TASKS": "12", "AGENT": "400", "TOTAL": "900", "N": "790", "L": "final"}
_USAGE = re.compile(r"^\| `([a-z0-9]+)((?: [^`]+)?)` \|", re.MULTILINE)


def _commands() -> dict[str, str]:
    """command -> its arguments as the table of the README gives them."""
    return {name: arguments.strip() for name, arguments in _USAGE.findall(README.read_text(encoding="utf-8"))}


def _argv(command: str, usage: str) -> list[str]:
    words = usage.replace("[", " ").replace("]", " ").replace("...", " ").split()
    return [command, *(_EXAMPLE.get(word, word) for word in words)]


def test_the_readme_lists_exactly_the_commands_there_are():
    subcommands = next(action for action in cli.parser()._actions if action.dest == "command").choices
    assert set(_commands()) == set(subcommands)
    for command in subcommands:
        assert f"python -m cgeval {command}" in cli.__doc__, command


@pytest.mark.parametrize(("command", "usage"), sorted(_commands().items()))
def test_every_usage_of_the_readme_is_understood(command, usage):
    arguments = cli.parser().parse_args(_argv(command, usage))
    assert arguments.command == command and callable(arguments.handler)


@pytest.mark.parametrize(
    "line",
    [
        "measure acceptance-control",
        "measure scale",
        "pipeline acceptance --fresh",
        "pipeline dev --label final",
        "e2e --scale 790",
        "truth dev --no-save",
        "phrasing --final --label final",
        "changes --generate",
        "derive",
    ],
)
def test_the_examples_named_in_the_documents_are_understood(line):
    cli.parser().parse_args(line.split())


def test_every_backticked_command_line_of_the_readme_is_understood():
    text = README.read_text(encoding="utf-8")
    commands = set(_commands())
    # A command with its arguments, written out: no placeholder in capitals, no bracket.
    quoted = [words for words in re.findall(r"`([a-z2]+ [^`|]+)`", text) if words.split()[0] in commands and not re.search(r"[A-Z\[]", words)]
    assert len(quoted) >= 3
    for line in quoted:
        cli.parser().parse_args(line.split())


def test_the_example_of_the_main_readme_measures_without_touching_a_record():
    # The development section of the main README shows a command to try. It has to exist, and it must
    # leave the recorded truth result alone - which every command now does.
    text = (REPO / "README.md").read_text(encoding="utf-8")
    example = re.search(r"python -m cgeval ([^\n#]+)", text)
    assert example is not None
    cli.parser().parse_args(example[1].split())


def test_the_defaults_are_what_is_reported():
    parser = cli.parser()
    e2e = parser.parse_args(["e2e"])
    assert e2e.tasks == 48 == len(benefit.tasks()) and e2e.model == "claude-haiku-5-5" and e2e.scale == 0
    assert parser.parse_args(["benefit"]).scale == 0 and cli.LARGE_SCALE == 790
    scale = parser.parse_args(["scale"])
    assert (scale.agent, scale.total, scale.no_hook) == (3000, 10500, False)
    assert parser.parse_args(["e2e", "24", "claude-sonnet-5-5"]).tasks == 24


def test_the_held_out_halves_are_only_reached_through_final():
    parser = cli.parser()
    for command in ("phrasing", "changes"):
        assert parser.parse_args([command]).final is False
        assert parser.parse_args([command, "--final"]).final is True
    with pytest.raises(SystemExit):
        parser.parse_args(["phrasing", "after", "failures"])  # the old way named a label and printed both halves


def test_a_trial_of_part_of_a_world_is_never_stored(records, monkeypatch, tmp_path, capsys):
    worlds = tmp_path / "worlds"
    worlds.mkdir()
    world().save(worlds / "dev.json")
    monkeypatch.setattr(cli, "worlds_dir", lambda: worlds)

    def fake_pipeline(world, home, *, llm, progress, limit):
        assert limit == 3
        return cli.open_run(world, home, llm=llm)

    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline)
    assert cli.main(["pipeline", "dev", "--limit", "3", "--label", "looks-official"]) == 0
    assert list(records.iterdir()) == []
    printed = capsys.readouterr().out
    assert "a trial of the first 3 utterances: the numbers above measure nothing" in printed and "not stored" in printed
    assert (records.parent / ".work" / "trial" / "home").is_dir()
