"""Running out of quota is a wait, not a failed run.

On 27 December a batch of six runs lost four of them to one refusal: the
researcher said RESOURCE_EXHAUSTED, and the batch asked again three more
times, writing a failed run into the notebook each time. These tests pin the
behaviour that replaced it — the refusal stops the batch, states when the
window reopens, records nothing and spends no idea.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nmr.agent.driver import Driver, DriverConfig  # noqa: E402
from nmr.agent.inbox import Inbox  # noqa: E402
from nmr.agent.loop import LoopConfig, LoopPaths, ResearchLoop  # noqa: E402
from nmr.agent.notebook import Notebook  # noqa: E402
from nmr.agent.researcher import (  # noqa: E402
    QuotaExhausted,
    parse_reset_seconds,
)

AGY_REFUSAL = (
    'error: {"error":{"message":"Quota exceeded for this window. Upgrade '
    'your subscription to increase your limits. Resets in 44h19m17s.",'
    '"status":"RESOURCE_EXHAUSTED","error_code":429}}'
)


# --------------------------------------------------------------------------
# reading the reset time out of the refusal
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    (AGY_REFUSAL, 44 * 3600 + 19 * 60 + 17),
    ("Resets in 44h18m7s.", 44 * 3600 + 18 * 60 + 7),
    ("resets in 2h5m", 2 * 3600 + 5 * 60),
    ("Resets in 90s", 90),
    ("Resets in 30m", 1800),
    ("out of quota", None),
    ("", None),
    (None, None),
])
def test_the_reset_time_is_read_out_of_the_refusal(text, expected):
    assert parse_reset_seconds(text) == expected


def test_the_error_says_the_reset_as_a_clock_time():
    error = QuotaExhausted("out of quota", resets_in_s=3 * 3600)
    assert error.resets_at == pytest.approx(time.time() + 3 * 3600, abs=5)
    when = error.when()
    assert time.strftime("%H:%M", time.localtime(error.resets_at)) in when
    assert "3.0 h from now" in when


def test_an_error_with_no_stated_reset_says_so():
    error = QuotaExhausted("out of quota")
    assert error.resets_at is None
    assert "unknown" in error.when()


def test_the_reset_time_survives_a_refusal_longer_than_the_message():
    """`_tail` keeps only the last 200 characters of the refusal, so the time
    has to be read from the whole thing."""
    padded = "noise " * 200 + AGY_REFUSAL
    assert parse_reset_seconds(padded) == 44 * 3600 + 19 * 60 + 17


# --------------------------------------------------------------------------
# a batch stops instead of asking again
# --------------------------------------------------------------------------

class OutOfQuota:
    """A researcher with nothing left in this window."""

    name = "antigravity:test"
    consumes_ideas = True

    def __init__(self, resets_in_s: float | None = 44 * 3600) -> None:
        self.resets_in_s = resets_in_s
        self.calls = 0

    def propose(self, context):
        self.calls += 1
        raise QuotaExhausted(
            f"{self.name} is out of quota for this window",
            resets_in_s=self.resets_in_s,
        )


def make_loop(tmp_path, researcher, runs=6, idea="My own idea"):
    results = tmp_path / "results"
    results.mkdir(parents=True, exist_ok=True)
    inbox = tmp_path / "ideas/inbox.md"
    inbox.parent.mkdir(parents=True, exist_ok=True)
    inbox.write_text(f"# Inbox\n\n## [ ] {idea}\n\nTry it.\n")
    paths = LoopPaths(
        train=tmp_path / "train.parquet",
        validation=tmp_path / "val.parquet",
        test=tmp_path / "test.parquet",
        notebook=results / "notebook.jsonl",
        leaderboard=results / "leaderboard.jsonl",
        inbox=inbox,
        reports=tmp_path / "ideas/reports",
    )
    loop = ResearchLoop(researcher=researcher, paths=paths,
                        config=LoopConfig(runs=runs))
    loop.verify_scorer = lambda: 3  # no datasets in this test
    return loop


def test_a_batch_stops_at_the_first_refusal(tmp_path, capsys):
    researcher = OutOfQuota()
    loop = make_loop(tmp_path, researcher, runs=6)

    entries = loop.run()

    assert researcher.calls == 1, "it asked again after being told no"
    assert entries == []
    assert loop.quota_stop is not None
    assert loop.runs_left == 6
    out = capsys.readouterr().out
    assert "out of quota" in out
    assert "stays in the inbox" in out


def test_the_refusal_is_not_written_into_the_notebook(tmp_path):
    loop = make_loop(tmp_path, OutOfQuota(), runs=3)

    loop.run()

    assert Notebook(loop.paths.notebook).entries() == []


def test_the_refusal_does_not_spend_an_idea(tmp_path):
    loop = make_loop(tmp_path, OutOfQuota(), runs=3)

    loop.run()

    assert [i.title for i in Inbox(loop.paths.inbox).pending()] == ["My own idea"]


def test_the_runs_already_done_are_kept(tmp_path):
    """Two runs score, the third is refused: the two stay."""

    class ThenOutOfQuota(OutOfQuota):
        def propose(self, context):
            self.calls += 1
            if self.calls > 2:
                raise QuotaExhausted("out of quota", resets_in_s=3600)
            raise RuntimeError("not a quota problem")

    loop = make_loop(tmp_path, ThenOutOfQuota(), runs=5)
    entries = loop.run()

    assert len(entries) == 2, "the runs before the refusal were lost"
    assert loop.runs_left == 3
    assert len(Notebook(loop.paths.notebook).entries()) == 2


def test_the_message_names_the_runs_left_and_the_command(tmp_path):
    from run_agent import QUOTA_EXIT_CODE, quota_message

    class Args:
        runs = 6
        researcher = "antigravity"
        search_sample = 4000

    message = quota_message(QuotaExhausted("out", resets_in_s=7200), 4, Args())

    assert "4 of 6 runs not started" in message
    assert "--runs 4" in message
    assert "--search-sample 4000" in message
    assert "--researcher antigravity" in message
    assert QUOTA_EXIT_CODE != 0


def test_the_message_for_a_single_refused_run_asks_for_nothing_back(tmp_path):
    from run_agent import quota_message

    class Args:
        runs = 1
        researcher = "auto"
        search_sample = 0

    message = quota_message(QuotaExhausted("out", resets_in_s=7200), 0, Args())

    assert "--runs" not in message
    assert "the same command works again" in message


# --------------------------------------------------------------------------
# the driver waits until the stated time
# --------------------------------------------------------------------------

def make_driver(tmp_path, researcher=None, **config):
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ideas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ideas/inbox.md").write_text("# Idea inbox\n")
    settings = {"publish": False, "pause": 0.0, "refill_count": 0}
    settings.update(config)
    return Driver(researcher or OutOfQuota(), tmp_path,
                  DriverConfig(**settings))


def test_the_driver_waits_until_the_stated_reset_time(tmp_path):
    driver = make_driver(tmp_path, max_cycles=1, quota_wait=900.0,
                         quota_margin=120.0)
    waited: list[float] = []

    def sleep(seconds):
        waited.append(seconds)
        driver.request_stop("enough")

    driver.sleep = sleep
    driver.model_run = lambda: (_ for _ in ()).throw(
        QuotaExhausted("out of quota", resets_in_s=44 * 3600 + 19 * 60)
    )

    state = driver.run()

    assert waited == [44 * 3600 + 19 * 60 + 120.0], (
        "it guessed instead of using the time the refusal stated")
    assert state.quota_pauses == 1
    assert state.failure_streak == 0, "a quota wait counted as a failure"
    assert state.cycles == 0, "a quota wait counted as a cycle"


def test_the_driver_still_guesses_when_no_time_is_stated(tmp_path):
    driver = make_driver(tmp_path, max_cycles=0, quota_wait=100.0,
                         max_quota_wait=250.0)
    waited: list[float] = []

    def sleep(seconds):
        waited.append(seconds)
        if len(waited) >= 3:
            driver.request_stop("enough")

    driver.sleep = sleep
    driver.model_run = lambda: (_ for _ in ()).throw(
        QuotaExhausted("out of quota"))

    driver.run()

    assert waited == [100.0, 200.0, 250.0]


def test_an_unbelievable_reset_time_falls_back_to_the_guess(tmp_path):
    driver = make_driver(tmp_path, max_cycles=0, quota_wait=100.0)
    waited: list[float] = []

    def sleep(seconds):
        waited.append(seconds)
        driver.request_stop("enough")

    driver.sleep = sleep
    driver.model_run = lambda: (_ for _ in ()).throw(
        QuotaExhausted("out of quota", resets_in_s=400 * 24 * 3600))

    driver.run()

    assert waited == [100.0]


def test_the_status_file_says_when_the_quota_comes_back(tmp_path):
    from nmr.agent import status

    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results/notebook.jsonl").write_text("")
    (tmp_path / "results/leaderboard.jsonl").write_text("")
    (tmp_path / "ideas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ideas/inbox.md").write_text("# Inbox\n")
    (tmp_path / "ideas/harness-inbox.md").write_text("# Harness inbox\n")

    text, _data = status.summary(
        tmp_path,
        {"cycles": 3, "quota_pauses": 1,
         "quota_resets_at": "2026-12-30T16:05:00"},
    )

    assert "2026-12-30T16:05:00" in text
    assert "not a failure" in text
