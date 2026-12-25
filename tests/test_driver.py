"""Tests for the unattended driver, the status channel and the idea refill.

The driver's whole job is to not stop, so most of these are about the ways a
run can go wrong: a researcher that dies, one that runs out of quota, a stop
half way through, a second driver started by accident. The two safety claims
get a test each: nothing self-applies, and nothing but the results can be
pushed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nmr.agent import status  # noqa: E402
from nmr.agent.driver import (  # noqa: E402
    AlreadyRunning,
    Driver,
    DriverConfig,
    DriverState,
    HARNESS_RUN,
    MODEL_RUN,
)
from nmr.agent.inbox import AGENT_MARKER, Inbox  # noqa: E402
from nmr.agent.notebook import Entry, Notebook, STATUS_BROKEN, STATUS_SCORED  # noqa: E402
from nmr.agent.researcher import QuotaExhausted  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

class FakeResearcher:
    """Answers whatever the test lines up, in order."""

    name = "fake"

    def __init__(self, answers=None):
        self.answers = list(answers or [])
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            return json.dumps({"ideas": []})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_driver(tmp_path, researcher=None, **config) -> Driver:
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ideas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ideas/inbox.md").write_text("# Idea inbox\n")
    settings = {"publish": False, "pause": 0.0, "refill_count": 0}
    settings.update(config)
    driver = Driver(researcher or FakeResearcher(), tmp_path,
                    DriverConfig(**settings))
    return driver


def add_entry(driver: Driver, name: str, run_status: str = STATUS_SCORED,
              **kwargs) -> Entry:
    return Notebook(driver.paths.notebook).append(
        Entry(run_id=name, hypothesis="h", model_name=name, status=run_status,
              niche=("peak_set", "smiles", "generative"), **kwargs)
    )


# --------------------------------------------------------------------------
# the cycle policy
# --------------------------------------------------------------------------

def test_every_fifth_cycle_is_a_harness_run(tmp_path):
    driver = make_driver(tmp_path, harness_every=5)
    kinds = []
    for cycle in range(11):
        driver.state.cycles = cycle
        kinds.append(driver.next_kind())
    assert kinds[0] == MODEL_RUN
    assert kinds[5] == HARNESS_RUN
    assert kinds[10] == HARNESS_RUN
    assert kinds.count(HARNESS_RUN) == 2


def test_a_run_of_failures_brings_the_harness_run_forward(tmp_path):
    driver = make_driver(tmp_path, harness_every=5, harness_after_failures=3)
    driver.state.cycles = 1
    driver.state.failure_streak = 2
    assert driver.next_kind() == MODEL_RUN
    driver.state.failure_streak = 3
    assert driver.next_kind() == HARNESS_RUN


def test_the_seed_bank_is_never_asked_for_a_harness_patch(tmp_path):
    class NoGenerate:
        name = "scripted"

    driver = make_driver(tmp_path, NoGenerate(), harness_every=1)
    driver.state.cycles = 5
    assert driver.next_kind() == MODEL_RUN


def test_harness_runs_can_be_turned_off(tmp_path):
    driver = make_driver(tmp_path, harness_every=0)
    driver.state.cycles = 5
    assert driver.next_kind() == MODEL_RUN


# --------------------------------------------------------------------------
# it does not stop
# --------------------------------------------------------------------------

def test_a_cycle_that_raises_does_not_stop_the_driver(tmp_path):
    driver = make_driver(tmp_path, max_cycles=3)
    calls = {"n": 0}

    def explode():
        calls["n"] += 1
        raise RuntimeError("the model exploded")

    driver.model_run = explode
    state = driver.run()
    assert calls["n"] == 3
    assert state.cycles == 3
    assert "the model exploded" in (state.last_error or "")
    assert state.stopped_at


def test_quota_is_a_wait_not_an_end(tmp_path):
    driver = make_driver(tmp_path, max_cycles=2, quota_wait=120.0)
    waited: list[float] = []
    driver.sleep = waited.append
    outcomes = [QuotaExhausted("out of quota for this window"), "fine"]

    def run():
        answer = outcomes.pop(0)
        if isinstance(answer, Exception):
            raise answer
        driver.state.cycles += 1
        return answer

    driver.model_run = run
    state = driver.run()
    assert state.quota_pauses == 1
    assert waited and waited[0] == 120.0
    assert state.cycles >= 1


def test_the_quota_wait_doubles_up_to_a_cap(tmp_path):
    driver = make_driver(tmp_path, max_cycles=4, quota_wait=100.0,
                         max_quota_wait=250.0)
    waited: list[float] = []
    driver.sleep = waited.append

    def always_out():
        raise QuotaExhausted("still out")

    driver.model_run = always_out
    # max_cycles never advances, so stop it by hand after four waits.
    def sleep(seconds):
        waited.append(seconds)
        if len(waited) >= 4:
            driver.request_stop("enough")

    driver.sleep = sleep
    driver.run()
    assert waited[:4] == [100.0, 200.0, 250.0, 250.0]


def test_a_stop_finishes_the_step_and_saves_its_state(tmp_path):
    driver = make_driver(tmp_path, max_cycles=0)

    def run_then_stop():
        driver.request_stop("test asked it to")
        return "one run happened"

    driver.model_run = run_then_stop
    state = driver.run()
    assert state.cycles == 1
    assert state.stop_reason == "test asked it to"
    saved = json.loads((tmp_path / "results/driver_state.json").read_text())
    assert saved["cycles"] == 1


def test_it_resumes_from_the_state_on_disk(tmp_path):
    driver = make_driver(tmp_path, max_cycles=0)
    driver.model_run = lambda: driver.request_stop("done") or "ran"
    driver.run()
    again = make_driver(tmp_path)
    assert again.state.cycles == 1
    assert again.state.model_runs == driver.state.model_runs


def test_two_drivers_cannot_run_at_once(tmp_path):
    first = make_driver(tmp_path)
    first.acquire_lock()
    second = make_driver(tmp_path)
    with pytest.raises(AlreadyRunning):
        second.acquire_lock()
    first.release_lock()
    second.acquire_lock()  # the lock is free again
    second.release_lock()


def test_a_lock_from_a_dead_process_is_cleared(tmp_path):
    driver = make_driver(tmp_path)
    driver.lock_path.write_text(json.dumps({"pid": 2 ** 22, "started": "then"}))
    driver.acquire_lock()
    assert json.loads(driver.lock_path.read_text())["pid"] == os.getpid()
    driver.release_lock()


def test_the_notebook_is_only_ever_appended_to(tmp_path):
    driver = make_driver(tmp_path, max_cycles=2)
    add_entry(driver, "older_model")
    before = driver.paths.notebook.read_text()
    driver.model_run = lambda: "nothing to record"
    driver.run()
    assert driver.paths.notebook.read_text().startswith(before)


# --------------------------------------------------------------------------
# the ideas refill themselves
# --------------------------------------------------------------------------

def test_the_researcher_refills_the_idea_queue(tmp_path):
    researcher = FakeResearcher([json.dumps({"ideas": [
        {"title": "Count the methyl singlets first", "why": "because."},
        {"title": "Grow the molecule from fragments", "why": "two sentences."},
    ]})])
    driver = make_driver(tmp_path, researcher, refill_count=3, refill_below=2)
    line = driver.refill_ideas()
    assert "Count the methyl singlets first" in line
    inbox = Inbox(driver.paths.inbox)
    assert len(inbox.pending_by_author("agent")) == 2
    assert driver.state.ideas_added == 2


def test_adriens_ideas_are_still_taken_first(tmp_path):
    driver = make_driver(tmp_path)
    inbox = Inbox(driver.paths.inbox)
    inbox.add_ideas([("An idea the researcher had", "why")], limit=1)
    text = driver.paths.inbox.read_text()
    driver.paths.inbox.write_text(
        text + "\n## [ ] An idea Adrien had\n\nHis own words.\n")
    assert inbox.next_idea().title == "An idea Adrien had"
    assert [i.author for i in inbox.pending()] == ["agent", "user"]


def test_a_refill_does_not_repeat_an_idea_already_in_the_queue(tmp_path):
    researcher = FakeResearcher([json.dumps({"ideas": [
        {"title": "Count the methyl singlets", "why": "a"},
        {"title": "count the METHYL singlets!", "why": "b"},
    ]})])
    driver = make_driver(tmp_path, researcher, refill_count=3, refill_below=2)
    driver.refill_ideas()
    assert len(Inbox(driver.paths.inbox).pending()) == 1


def test_no_refill_while_the_queue_is_full_enough(tmp_path):
    researcher = FakeResearcher()
    driver = make_driver(tmp_path, researcher, refill_count=3, refill_below=2)
    Inbox(driver.paths.inbox).add_ideas(
        [("one", "a"), ("two", "b")], limit=2)
    assert driver.refill_ideas() == ""
    assert researcher.prompts == []  # no quota spent


def test_the_refill_prompt_shows_what_has_been_tried(tmp_path):
    researcher = FakeResearcher([json.dumps({"ideas": []})])
    driver = make_driver(tmp_path, researcher, refill_count=2, refill_below=5)
    add_entry(driver, "a_tried_model", STATUS_BROKEN, error="it crashed")
    driver.refill_ideas()
    prompt = researcher.prompts[0]
    assert "a_tried_model" in prompt
    assert "must not repeat" in prompt


def test_a_refill_that_answers_nonsense_does_not_stop_the_cycle(tmp_path):
    researcher = FakeResearcher(["not json at all"])
    driver = make_driver(tmp_path, researcher, refill_count=2, refill_below=5,
                         max_cycles=1)
    driver.model_run = lambda: "a model ran"
    state = driver.run()
    assert state.cycles == 1
    assert state.stopped_at


# --------------------------------------------------------------------------
# the status channel
# --------------------------------------------------------------------------

def test_the_status_report_counts_what_happened(tmp_path):
    driver = make_driver(tmp_path)
    add_entry(driver, "good_model", STATUS_SCORED,
              test_metrics={"top5_2d": 0.02, "top5": 0.01,
                            "mean_best_of_5_tanimoto": 0.3,
                            "formula_match": 1.0, "coverage": 0.9},
              test_spectra=38918, confirmed=True)
    add_entry(driver, "bad_model", STATUS_BROKEN, error="it crashed")
    text, data = status.summary(tmp_path)
    assert data["runs_total"] == 2
    assert data["runs_scored"] == 1
    assert data["runs_broken"] == 1
    assert data["best_model"] == "good_model"
    assert "good_model" in text
    assert "Research loop status" in text


def test_the_status_report_names_what_is_waiting_for_adrien(tmp_path):
    driver = make_driver(tmp_path)
    directory = tmp_path / "harness/proposals/20261222-a-change"
    directory.mkdir(parents=True)
    (directory / "review.json").write_text(json.dumps(
        {"change_id": "20261222-a-change", "accepted": True, "applied": False}))
    text, data = status.summary(tmp_path)
    assert data["harness_proposals_waiting_for_adrien"] == ["20261222-a-change"]
    assert "Waiting for Adrien" in text
    assert "Nothing applies" in text


def test_only_the_status_files_can_be_published(tmp_path):
    secret = tmp_path / "secret.py"
    secret.write_text("print('a model')\n")
    result = status.publish(tmp_path, {"secret.py": secret})
    assert "refused" in result
    assert "not in the published list" in result


def test_publishing_with_no_remote_is_a_line_of_text_not_a_crash(tmp_path):
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    markdown, json_path = status.write(tmp_path, {"cycles": 1})
    result = status.publish(tmp_path, {"status.md": markdown,
                                       "status.json": json_path})
    assert "status not pushed" in result or "could not" in result


def test_a_published_commit_holds_the_status_files_and_nothing_else(tmp_path):
    repository = tmp_path / "work"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
    repository.mkdir()
    for command in (
        ["git", "init", "--quiet"],
        ["git", "config", "user.email", "t@t"],
        ["git", "config", "user.name", "t"],
        ["git", "remote", "add", "origin", str(remote)],
    ):
        subprocess.run(command, cwd=repository, check=True)
    # A working tree that holds things that must never be pushed.
    (repository / "src").mkdir()
    (repository / "src/secret_model.py").write_text("print('mine')\n")
    (repository / "harness").mkdir()
    (repository / "harness/patch.diff").write_text("--- a/x\n")
    subprocess.run(["git", "add", "-A"], cwd=repository, check=True)

    markdown, json_path = status.write(repository, {"cycles": 2})
    result = status.publish(repository, {"status.md": markdown,
                                         "status.json": json_path})
    assert "status pushed" in result, result

    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", status.DEFAULT_BRANCH],
        cwd=remote, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert sorted(listed) == ["status.json", "status.md"]

    # And the working tree's own staged state survived the plumbing.
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"],
                            cwd=repository, capture_output=True, text=True,
                            check=True).stdout
    assert "src/secret_model.py" in staged


def test_a_second_publish_builds_on_the_first(tmp_path):
    repository = tmp_path / "work"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
    repository.mkdir()
    for command in (
        ["git", "init", "--quiet"],
        ["git", "config", "user.email", "t@t"],
        ["git", "config", "user.name", "t"],
        ["git", "remote", "add", "origin", str(remote)],
    ):
        subprocess.run(command, cwd=repository, check=True)
    for cycle in (1, 2):
        markdown, json_path = status.write(repository, {"cycles": cycle})
        assert "status pushed" in status.publish(
            repository, {"status.md": markdown, "status.json": json_path})
    log = subprocess.run(["git", "log", "--oneline", status.DEFAULT_BRANCH],
                         cwd=remote, capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()
    assert len(log) == 2


def make_repository(tmp_path) -> tuple[Path, Path]:
    repository, remote = tmp_path / "work", tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)],
                   cwd=repository, check=True)
    return repository, remote


def on_branch(remote: Path, name: str) -> str:
    return subprocess.run(["git", "show", f"{status.DEFAULT_BRANCH}:{name}"],
                          cwd=remote, capture_output=True, text=True,
                          check=True).stdout


def test_a_report_publishes_the_results_and_no_code(tmp_path):
    repository, remote = make_repository(tmp_path)
    driver = make_driver(repository)
    add_entry(driver, "good_model")
    (repository / "results/leaderboard.jsonl").write_text('{"model": "a"}\n')
    (repository / "ideas/reports").mkdir()
    (repository / "ideas/reports/20261222-an-idea.md").write_text("# An idea\n")
    (repository / "ideas/reports/model.py").write_text("print('mine')\n")
    (repository / "ideas/reports/link.md").symlink_to(repository / "ideas/inbox.md")
    with status.console_log(repository):
        print("agy did not answer within 2400s")

    result = status.report(repository)
    assert "status pushed" in result, result
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", status.DEFAULT_BRANCH],
        cwd=remote, capture_output=True, text=True, check=True).stdout.split()
    assert sorted(listed) == sorted([
        "console-tail.txt", "ideas/reports/20261222-an-idea.md",
        "results/leaderboard.jsonl", "results/notebook.jsonl",
        "status.json", "status.md"])
    assert "good_model" in on_branch(remote, "results/notebook.jsonl")
    assert "did not answer within 2400s" in on_branch(remote, "console-tail.txt")


@pytest.mark.parametrize("name", [
    "ideas/reports/../../src/x.md", "ideas/reports/sub/x.md",
    "ideas/reports/x.py", "ideas/inbox.md", "results/console.log",
])
def test_a_name_that_only_looks_like_a_report_is_refused(tmp_path, name):
    assert "refused" in status.publish(tmp_path, {name: tmp_path / "x"})


def test_what_is_published_is_redacted_and_the_disk_is_not(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "abcdef-123456-value")
    repository, remote = make_repository(tmp_path)
    driver = make_driver(repository)
    error = ("/Users/someone/work/x.py failed for a.person@example.com with "
             "AIzaSy" + "A" * 33 + " and abcdef-123456-value, "
             "https://user:pw@host/x")
    add_entry(driver, "leaky", STATUS_BROKEN, error=error)
    before = driver.paths.notebook.read_text()
    assert "status pushed" in status.report(repository)
    for name in ("results/notebook.jsonl", "status.md", "status.json"):
        text = on_branch(remote, name)
        for secret in ("someone", "a.person", "AIza", "abcdef-123456", "user:pw"):
            assert secret not in text, (name, secret)
    assert json.loads(on_branch(remote, "results/notebook.jsonl"))["error"]
    assert driver.paths.notebook.read_text() == before


def test_redaction_leaves_molecules_alone():
    smiles = "C[C@@H](N)C(=O)O.CC[C@H](C)c1ccc(Cl)cc1"
    assert status.redact(smiles) == smiles


def test_the_console_tail_is_bounded_and_streams_are_restored(tmp_path):
    before = sys.stdout, sys.stderr
    with pytest.raises(RuntimeError):
        with status.console_log(tmp_path):
            for number in range(1000):
                print("line", number)
            raise RuntimeError
    assert (sys.stdout, sys.stderr) == before
    tail = status._console_tail((tmp_path / "results/console.log").read_text())
    assert "line 999" in tail and "line 5\n" not in tail
    assert len(tail.splitlines()) <= status.CONSOLE_TAIL_LINES


def test_a_report_that_cannot_be_written_is_a_line_not_a_crash(tmp_path):
    (tmp_path / "results").write_text("a file where the directory should be")
    assert "status not pushed" in status.report(tmp_path)


def test_the_loop_reports_after_each_run_not_at_the_end(tmp_path):
    driver = make_driver(tmp_path)
    driver.loop.config.runs = 3
    order = []

    def run_once(index):
        order.append(f"run {index}")
        return add_entry(driver, f"m{index}")

    driver.loop.run_once = run_once
    driver.loop.run(on_run=lambda entry: order.append(f"push {entry.model_name}"))
    assert order == ["run 0", "push m0", "run 1", "push m1", "run 2", "push m2"]


def agent_script():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/run_agent.py"
    spec = importlib.util.spec_from_file_location("run_agent_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name, flag, pushes", [
    ("antigravity:x", None, 1), ("antigravity:x", False, 0),
    ("scripted", None, 0), ("scripted", True, 1),
])
def test_run_agent_publishes_by_default_except_for_the_seed_bank(
        monkeypatch, name, flag, pushes):
    from types import SimpleNamespace

    script = agent_script()
    pushed = []
    monkeypatch.setattr(script, "build_researcher",
                        lambda *a: SimpleNamespace(name=name))
    monkeypatch.setattr(script.status, "report",
                        lambda *a, **k: pushed.append(k) or "status pushed")
    monkeypatch.setattr(script, "run_loop",
                        lambda args, paths, researcher, push: push() or 0)
    args = SimpleNamespace(researcher="auto", model=None, researcher_timeout=None,
                           publish=flag, branch="b", remote="origin")
    assert script.research(args, None) == 0
    assert len(pushed) == pushes


# --------------------------------------------------------------------------
# the safety claims
# --------------------------------------------------------------------------

def test_the_driver_never_applies_a_harness_patch(tmp_path):
    """A harness cycle writes a proposal and leaves the tree alone."""
    from nmr.agent import meta

    driver = make_driver(tmp_path, harness_every=1)
    applied: list[str] = []

    class Proposal:
        change_id = "20261222-a-change"

    class Verdict:
        ok = True
        reasons: list[str] = []

    def fake_propose(self):
        return Proposal(), Verdict()

    original = meta.HarnessRun.propose
    meta.HarnessRun.propose = fake_propose
    original_apply = meta.mark_applied
    meta.mark_applied = lambda *a, **k: applied.append(a) or {}
    try:
        line = driver.harness_run()
    finally:
        meta.HarnessRun.propose = original
        meta.mark_applied = original_apply
    assert "waiting for Adrien" in line
    assert "nothing was applied" in line
    assert applied == []


def test_the_driver_protects_itself_from_harness_patches():
    from nmr.agent import protected

    for path in ("src/nmr/agent/driver.py", "src/nmr/agent/status.py",
                 "scripts/run_forever.py"):
        assert protected.is_protected(path), path
        assert not protected.in_surface(path), path


def test_state_survives_a_corrupt_file(tmp_path):
    path = tmp_path / "driver_state.json"
    path.write_text("{ this is not json")
    state = DriverState.load(path)
    assert state.cycles == 0
    assert state.started
