"""Tests for compact-prompt timeout retries in AntigravityResearcher."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmr.agent.researcher import (  # noqa: E402
    AntigravityResearcher,
    Context,
    DEFAULT_AGY_RETRY_TIMEOUT,
    QuotaExhausted,
    ResearcherFailed,
    ResearcherTimeout,
)


def _sample_context(*, idea: str | None = None, explore: bool = False) -> Context:
    leaderboard = "\n".join(
        f"  model_{i} (peak_setxsmilesxhybrid): top5_2d=0.{30 - i:02d}0 "
        f"top5=0.{25 - i:02d}0 tanimoto=0.500 formula=1.00 sane=1.00 "
        f"valid=1.00 novel=1.00 coverage=0.98 n=4000 scorer=v3"
        for i in range(10)
    )
    niches = "\n".join(
        f"  peak_set x smiles x family_{i}: model_{i} top5_2d=0.100"
        for i in range(8)
    )
    recent = "\n".join(f"  recent_{i}: scored" for i in range(5))
    return Context(
        leaderboard=leaderboard,
        niches=niches,
        recent=recent,
        idea=idea,
        explore=explore,
        inputs=["peak_set", "binned_grid"],
        outputs=["smiles", "selfies"],
        already_used_names=["model_0", "model_1"],
        weakest="\n".join(f"  niche_{i}: 0.0{i}00" for i in range(5)),
        untried=[f"cell_{i}" for i in range(10)],
    )


def _ok_payload(name: str = "compact_model", notes: str = "fast baseline") -> str:
    return json.dumps(
        {
            "hypothesis": "a focused model avoids stalling",
            "model_name": name,
            "input_representation": "peak_set",
            "output_representation": "smiles",
            "family": "rules",
            "notes": notes,
            "code": "class M: pass\n",
        }
    )


def test_compact_prompt_is_shorter_and_keeps_hard_constraints():
    ctx = _sample_context(idea="Try grouping peaks by chemical shift region.")
    full = ctx.as_prompt()
    compact = ctx.as_compact_prompt()

    assert len(compact) < len(full) * 0.65
    for must_keep in (
        "n_h",
        "molecular_formula",
        "top5_2d",
        "is_sane",
        "@register_model",
        "eval()",
        "Try grouping peaks by chemical shift region.",
        "model_0",
    ):
        assert must_keep in compact, must_keep
    assert "more omitted" in compact
    assert "recent_4" not in compact


def test_compact_prompt_preserves_explore_targets():
    ctx = _sample_context(explore=True)
    compact = ctx.as_compact_prompt()
    assert "explore" in compact.lower()
    assert "niche_0" in compact
    assert "cell_0" in compact
    assert "cell_9" not in compact


def test_timeout_triggers_one_compact_prompt_retry(monkeypatch):
    calls: list[tuple[str, float]] = []

    def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
        if cmd[1:3] == ["login", "--status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        prompt = cmd[cmd.index("-p") + 1]
        calls.append((prompt, timeout))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_ok_payload("salvaged_model", "simple"), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    researcher = AntigravityResearcher(timeout=2400.0, retry_timeout=600.0)
    ctx = _sample_context()

    proposal = researcher.propose(ctx)
    assert proposal.model_name == "salvaged_model"
    assert "salvaged on compact-prompt retry" in proposal.notes
    assert len(calls) == 2
    assert calls[0] == (ctx.as_prompt(), 2400.0)
    assert calls[1] == (ctx.as_compact_prompt(), 600.0)
    assert len(calls[1][0]) < len(calls[0][0])


def test_double_timeout_raises_short_researcher_timeout(monkeypatch):
    calls = 0

    def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
        nonlocal calls
        if cmd[1:3] == ["login", "--status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        calls += 1
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    researcher = AntigravityResearcher(timeout=2400.0)

    with pytest.raises(ResearcherTimeout) as exc_info:
        researcher.propose(_sample_context())

    assert isinstance(exc_info.value, ResearcherFailed)
    assert calls == 2
    message = str(exc_info.value)
    assert "2400s" in message
    assert f"{DEFAULT_AGY_RETRY_TIMEOUT:.0f}s" in message
    assert len(message) < 160
    assert "You are the researcher" not in message


def test_quota_and_nonzero_exit_are_not_retried(monkeypatch):
    for code, expected in ((AntigravityResearcher.QUOTA_EXIT_CODE, QuotaExhausted),
                           (1, ResearcherFailed)):
        calls = 0

        def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
            nonlocal calls
            if cmd[1:3] == ["login", "--status"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            calls += 1
            return subprocess.CompletedProcess(cmd, code, stdout="", stderr="err")

        monkeypatch.setattr(subprocess, "run", fake_run)
        researcher = AntigravityResearcher(timeout=120.0)
        with pytest.raises(expected):
            researcher.propose(_sample_context())
        assert calls == 1


def test_quota_exhausted_on_retry_propagates(monkeypatch):
    calls = 0

    def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
        nonlocal calls
        if cmd[1:3] == ["login", "--status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        calls += 1
        if calls == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
        return subprocess.CompletedProcess(
            cmd, AntigravityResearcher.QUOTA_EXIT_CODE, stdout="", stderr="limit"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    researcher = AntigravityResearcher(timeout=120.0)
    with pytest.raises(QuotaExhausted):
        researcher.propose(_sample_context())
    assert calls == 2


def test_max_timeout_retries_zero_disables_retry(monkeypatch):
    calls = 0

    def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
        nonlocal calls
        if cmd[1:3] == ["login", "--status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        calls += 1
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    researcher = AntigravityResearcher(timeout=120.0, max_timeout_retries=0)
    with pytest.raises(ResearcherTimeout):
        researcher.propose(_sample_context())
    assert calls == 1


def test_normal_call_does_not_retry_or_tag_notes(monkeypatch):
    calls = 0

    def fake_run(cmd, *, capture_output, text=False, timeout=None, check=False):
        nonlocal calls
        if cmd[1:3] == ["login", "--status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        calls += 1
        return subprocess.CompletedProcess(
            cmd, 0, stdout=_ok_payload("normal_model", "clean run"), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    researcher = AntigravityResearcher(timeout=120.0)
    proposal = researcher.propose(_sample_context())
    assert calls == 1
    assert proposal.model_name == "normal_model"
    assert proposal.notes == "clean run"
