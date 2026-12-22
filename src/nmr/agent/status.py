"""The outward channel: one small status file, and a branch that holds nothing
else.

The driver runs on Adrien's Mac. Nothing on that machine can start a session in
the project, so the loop cannot report by waking anyone up; it has to leave its
report somewhere that can be read later. This module writes that report and
pushes it to a branch of its own.

The push is built with git plumbing rather than `git commit`, on a temporary
index, from a tree assembled file by file out of `PUBLISHED` and nothing else.
That is the point of doing it the hard way: the driver runs unattended beside a
working tree that holds generated models and proposed harness patches, and this
code physically cannot put any of them in a commit. There is no `git add`, no
`-a`, and the working tree's index is never touched.

    results/status.md    the report, for a person
    results/status.json  the same numbers, for a program

Both are written into the working tree too (and git-ignored there), so
`--status-only` is useful without a remote.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Sequence

from .inbox import Inbox
from .notebook import (
    Entry,
    NicheGrid,
    Notebook,
    STATUS_BROKEN,
    STATUS_REJECTED,
    STATUS_SCORED,
    metrics_line,
)

#: The only paths that may ever reach the status branch, by their name in the
#: commit. Anything else is not published, whatever asks for it.
PUBLISHED: tuple[str, ...] = ("status.md", "status.json")

#: The branch the report is pushed to. It shares no history with `main`: its
#: first commit has no parent, so nothing of the code is ever in it.
DEFAULT_BRANCH = "research-status"

PUSH_TIMEOUT = 180.0


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def summary(
    root: Path,
    state: dict | None = None,
    recent: int = 8,
) -> tuple[str, dict]:
    """The report as Markdown and as JSON, from the notebook on disk."""
    root = Path(root)
    notebook = Notebook(root / "results/notebook.jsonl")
    entries = notebook.entries()
    inbox = Inbox(root / "ideas/inbox.md")
    state = state or {}

    scored = [e for e in entries if e.status == STATUS_SCORED]
    best = notebook.best(5)
    waiting = _waiting_proposals(root)
    unconfirmed = notebook.unconfirmed()

    data = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runs_total": len(entries),
        "runs_scored": len(scored),
        "runs_rejected": sum(e.status == STATUS_REJECTED for e in entries),
        "runs_broken": sum(e.status == STATUS_BROKEN for e in entries),
        "niches_filled": NicheGrid(entries).filled,
        "best_score": round(max((e.score for e in scored), default=0.0), 6),
        "best_top5_2d": round(max(
            (e.test_metrics.get("top5_2d", e.test_metrics.get("top5", 0.0))
             for e in scored), default=0.0), 6),
        "best_model": best[0].model_name if best else None,
        "ideas_waiting_from_adrien": len(inbox.pending_by_author("user")),
        "ideas_waiting_from_researcher": len(inbox.pending_by_author("agent")),
        "harness_proposals_waiting_for_adrien": waiting,
        "unconfirmed_models": [e.model_name for e in unconfirmed],
        "driver": state,
        "recent": [
            {
                "run_id": e.run_id,
                "model": e.model_name,
                "status": e.status,
                "niche": list(e.niche or ()),
                "top5_2d": e.test_metrics.get("top5_2d"),
                "score": round(e.score, 6) if e.status == STATUS_SCORED else None,
                "seconds": e.duration_s,
                "error": e.error,
            }
            for e in entries[-recent:]
        ],
    }
    return _markdown(data, best, entries[-recent:], state), data


def _waiting_proposals(root: Path) -> list[str]:
    """Harness changes the review accepted and Adrien has not applied."""
    directory = Path(root) / "harness/proposals"
    if not directory.is_dir():
        return []
    waiting = []
    for review in sorted(directory.glob("*/review.json")):
        try:
            data = json.loads(review.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("accepted") and not data.get("applied"):
            waiting.append(str(data.get("change_id") or review.parent.name))
    return waiting


def _markdown(data: dict, best: Sequence[Entry], recent: Sequence[Entry],
              state: dict) -> str:
    lines = [
        "# Research loop status",
        "",
        f"Written {data['written_at']} by the driver on Adrien's machine.",
        "",
        "## Where it stands",
        "",
        f"- {data['runs_total']} runs so far, {data['runs_scored']} of them "
        f"scored ({data['runs_rejected']} rejected, {data['runs_broken']} "
        "broken).",
        f"- Best top-5 (2D) on the frozen test set: "
        f"{data['best_top5_2d'] * 100:.2f}%"
        + (f", by `{data['best_model']}`." if data["best_model"] else "."),
        f"- Niches with a scored model: {data['niches_filled']}.",
        f"- Ideas waiting: {data['ideas_waiting_from_adrien']} of Adrien's, "
        f"{data['ideas_waiting_from_researcher']} of the researcher's own.",
    ]
    if data["harness_proposals_waiting_for_adrien"]:
        lines.append(
            "- **Waiting for Adrien:** harness changes "
            + ", ".join(f"`{name}`" for name in
                        data["harness_proposals_waiting_for_adrien"])
            + " passed review and have not been applied. Nothing applies "
              "itself."
        )
    if data["unconfirmed_models"]:
        lines.append(
            "- Scored on a sample only, worth confirming on the whole test "
            "set: " + ", ".join(f"`{n}`" for n in data["unconfirmed_models"][:6])
        )
    if state:
        lines += [
            "",
            "## The driver",
            "",
            f"- Cycles completed: {state.get('cycles', 0)} "
            f"({state.get('model_runs', 0)} model runs, "
            f"{state.get('harness_runs', 0)} harness runs).",
            f"- Started: {state.get('started', 'unknown')}; "
            f"last step finished: {state.get('last_step_at', 'unknown')}.",
            f"- Failures in a row right now: {state.get('failure_streak', 0)}.",
            f"- Times it waited for quota: {state.get('quota_pauses', 0)}.",
        ]
        if state.get("last_error"):
            lines.append(f"- Last error it survived: {state['last_error']}")
        if state.get("stopped_at"):
            lines.append(
                f"- **Stopped** at {state['stopped_at']}: "
                f"{state.get('stop_reason', 'no reason recorded')}. Restart it "
                "with the same command; it picks up where it left off."
            )
    lines += ["", "## Best models", ""]
    lines += [f"- `{e.model_name}` ({'x'.join(e.niche or ('?', '?', '?'))}): "
              f"{metrics_line(e)}" for e in best] or ["- nothing scored yet"]
    lines += ["", "## The last few runs", ""]
    for entry in reversed(list(recent)):
        tail = ""
        if entry.status == STATUS_SCORED:
            tail = (f" — top5_2d="
                    f"{entry.test_metrics.get('top5_2d', 0.0):.3f}, "
                    f"score={entry.score:.4f}")
        elif entry.error:
            tail = f" — {entry.error[:120]}"
        lines.append(f"- `{entry.model_name}`: {entry.status}"
                     f" in {entry.duration_s:.0f}s{tail}")
    lines += [
        "",
        "---",
        "",
        "This branch holds this file and nothing else, by construction: the "
        "driver builds the commit out of a fixed list of paths, so no model "
        "code and no harness patch can reach it.",
        "",
    ]
    return "\n".join(lines)


def write(root: Path, state: dict | None = None) -> tuple[Path, Path]:
    """Write both files into `results/`, and return their paths."""
    text, data = summary(root, state)
    results = Path(root) / "results"
    results.mkdir(parents=True, exist_ok=True)
    markdown_path = results / "status.md"
    json_path = results / "status.json"
    markdown_path.write_text(text)
    json_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return markdown_path, json_path


# --------------------------------------------------------------------------
# The push: plumbing only, a fixed list of paths
# --------------------------------------------------------------------------

def _git(root: Path, *args: str, env: dict | None = None,
         timeout: float = 60.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True,
        timeout=timeout, check=False, env=env,
    )


def publish(
    root: Path,
    files: dict[str, Path],
    branch: str = DEFAULT_BRANCH,
    remote: str = "origin",
    message: str | None = None,
) -> str:
    """Commit `files` onto `branch` and push it. Returns a one-line result.

    `files` maps a name in `PUBLISHED` to a file on disk. A name outside that
    list is refused: this function is the only thing in the driver that can
    write to the remote, and it can write two files.

    Never raises. A machine that is offline, a remote that rejects the push, a
    missing git: all of them come back as a line of text, because a status push
    failing must not stop the research.
    """
    root = Path(root)
    for name in files:
        if name not in PUBLISHED:
            return f"refused to publish {name!r}: not in the published list"

    index = root / ".git" / "status-index"
    environment = dict(
        os.environ,
        GIT_INDEX_FILE=str(index),
        GIT_AUTHOR_NAME="nmr research driver",
        GIT_AUTHOR_EMAIL="driver@localhost",
        GIT_COMMITTER_NAME="nmr research driver",
        GIT_COMMITTER_EMAIL="driver@localhost",
    )
    try:
        index.unlink(missing_ok=True)
        # An empty index, so the working tree's own staged state is irrelevant.
        if _git(root, "read-tree", "--empty", env=environment).returncode != 0:
            return "could not build an empty index for the status commit"

        for name, path in sorted(files.items()):
            blob = _git(root, "hash-object", "-w", "--", str(path))
            if blob.returncode != 0:
                return f"could not store {name}: {_tail(blob.stderr)}"
            added = _git(root, "update-index", "--add", "--cacheinfo",
                         f"100644,{blob.stdout.strip()},{name}", env=environment)
            if added.returncode != 0:
                return f"could not add {name}: {_tail(added.stderr)}"

        tree = _git(root, "write-tree", env=environment)
        if tree.returncode != 0:
            return f"could not write the status tree: {_tail(tree.stderr)}"
        tree_sha = tree.stdout.strip()

        # Pick up whatever is on the remote branch, so the push fast-forwards.
        _git(root, "fetch", "--quiet", remote, f"{branch}:refs/status/{branch}",
             timeout=PUSH_TIMEOUT)
        parent = _git(root, "rev-parse", "--verify", "--quiet",
                      f"refs/status/{branch}").stdout.strip()

        arguments = ["commit-tree", tree_sha]
        if parent:
            arguments += ["-p", parent]
        arguments += ["-m", message or
                      f"status {time.strftime('%Y-%m-%d %H:%M:%S')}"]
        commit = _git(root, *arguments, env=environment)
        if commit.returncode != 0:
            return f"could not commit the status: {_tail(commit.stderr)}"
        commit_sha = commit.stdout.strip()

        pushed = _git(root, "push", remote,
                      f"{commit_sha}:refs/heads/{branch}", timeout=PUSH_TIMEOUT)
        if pushed.returncode != 0:
            return f"status not pushed: {_tail(pushed.stderr)}"
        _git(root, "update-ref", f"refs/status/{branch}", commit_sha)
        return f"status pushed to {branch} ({commit_sha[:8]})"
    except (OSError, subprocess.SubprocessError) as error:
        return f"status not pushed: {type(error).__name__}: {error}"
    finally:
        try:
            index.unlink(missing_ok=True)
        except OSError:
            pass


def _tail(text: str, limit: int = 160) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned[-limit:] if cleaned else "(no output)"


__all__ = ["DEFAULT_BRANCH", "PUBLISHED", "publish", "summary", "write"]
