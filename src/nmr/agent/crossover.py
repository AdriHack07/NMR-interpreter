"""Crossover runs: cross-breed the two best models in the notebook.

Beside a normal model run and a harness run, a crossover run selects two strong
scored models from the notebook (by default the two highest-scoring distinct
models under the latest scorer version), loads both models' Python source
files along with their scores, strata breakdowns, hypotheses, and (when saved
guesses exist) per-spectrum disagreement rate, and asks the researcher to write
ONE new model that keeps what worked in both.

The resulting proposal goes through the exact same guardrails, tuning loop,
scorer, prediction recorder and notebook/leaderboard path as any other model
run, without consuming pending ideas from the inbox.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..chem.checkers import canonical_smiles, skeleton
from ..registry import experiments_dir
from .ensemble import resolve_prediction_path
from .notebook import Entry, Notebook, metrics_line, scorer_version_of
from .predictions import load_predictions

#: Default character cap per parent source file in the full crossover prompt.
#: Keeps two large experiment modules well below subprocess argv limits while
#: preserving complete source for compact models.
DEFAULT_MAX_CODE_CHARS = 35_000
#: Tighter per-parent code cap used on the compact-prompt timeout retry.
DEFAULT_COMPACT_CODE_CHARS = 8_000


@dataclass(frozen=True)
class ParentModel:
    """One scored parent model together with its readable Python source."""

    entry: Entry
    source_path: Path
    source: str

    @property
    def model_name(self) -> str:
        return self.entry.model_name

    @property
    def score(self) -> float:
        return self.entry.score

    @property
    def niche(self) -> tuple[str, str, str] | None:
        return self.entry.niche


def _is_ensemble_entry(entry: Entry) -> bool:
    return bool(
        entry.niche and len(entry.niche) >= 3 and entry.niche[2] == "ensemble"
    )


def resolve_model_source(
    entry: Entry, root: Path | None = None
) -> Path | None:
    """Locate the Python source file for a notebook entry.

    Handles both exact recorded paths and entries recorded on another machine
    or checkout directory by falling back to `src/nmr/models/experiments/` and
    `src/nmr/agent/seed_models/`.
    """
    candidates: list[Path] = []
    if entry.code_path:
        raw = Path(entry.code_path)
        candidates.append(raw)
        if root is not None:
            candidates.append(Path(root) / raw)
            normalised = str(entry.code_path).replace("\\", "/")
            marker = normalised.find("src/")
            if marker >= 0:
                candidates.append(Path(root) / normalised[marker:])
        if raw.name:
            candidates.append(experiments_dir() / raw.name)
            if root is not None:
                candidates.append(
                    Path(root)
                    / "src"
                    / "nmr"
                    / "models"
                    / "experiments"
                    / raw.name
                )

    if entry.model_name:
        filename = f"{entry.model_name}.py"
        candidates.append(experiments_dir() / filename)
        if root is not None:
            candidates.append(
                Path(root)
                / "src"
                / "nmr"
                / "models"
                / "experiments"
                / filename
            )
        seed_dir = Path(__file__).resolve().parent / "seed_models"
        candidates.append(seed_dir / filename)
        if root is not None:
            candidates.append(
                Path(root) / "src" / "nmr" / "agent" / "seed_models" / filename
            )

    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.is_file():
                return resolved
        except OSError:
            continue
    return None


def _load_parent(entry: Entry, root: Path | None = None) -> ParentModel | None:
    path = resolve_model_source(entry, root=root)
    if path is None:
        return None
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not source.strip():
        return None
    return ParentModel(entry=entry, source_path=path, source=source)


def select_parents(
    notebook: Notebook,
    *,
    model_names: Sequence[str] | None = None,
    distinct_niches: bool = False,
    confirmed_only: bool = False,
    root: Path | None = None,
) -> tuple[ParentModel, ParentModel]:
    """Select two scored parent models with readable source code.

    When `model_names` is given, picks those exact two distinct models.
    Otherwise ranks distinct non-ensemble models within the highest scorer
    version present in the notebook (so incomparable scorer versions are never
    mixed) and returns the top two. When `distinct_niches` is True, the second
    parent is the highest-scoring model whose niche differs from the first.
    """
    scored = [
        e for e in notebook.scored() if (not confirmed_only or e.confirmed)
    ]

    if model_names is not None:
        names = [str(name).strip() for name in model_names if str(name).strip()]
        if len(names) != 2 or names[0] == names[1]:
            raise ValueError(
                "crossover requires exactly two distinct model names"
            )
        chosen: list[ParentModel] = []
        for name in names:
            matches = [
                (idx, e) for idx, e in enumerate(scored) if e.model_name == name
            ]
            if not matches:
                raise ValueError(f"no scored run found for model {name!r}")
            best_entry = max(
                matches,
                key=lambda item: (
                    scorer_version_of(item[1]),
                    1 if item[1].confirmed else 0,
                    item[1].score,
                    item[0],
                ),
            )[1]
            parent = _load_parent(best_entry, root=root)
            if parent is None:
                raise ValueError(
                    f"no readable source file found for model {name!r}"
                )
            chosen.append(parent)
        return chosen[0], chosen[1]

    eligible: list[tuple[int, Entry, Path]] = []
    for idx, entry in enumerate(scored):
        if _is_ensemble_entry(entry):
            continue
        path = resolve_model_source(entry, root=root)
        if path is None:
            continue
        eligible.append((idx, entry, path))

    if not eligible:
        raise ValueError(
            "need at least 2 distinct scored models with source code to "
            "cross-breed (found 0)"
        )

    latest_version = max(scorer_version_of(e) for _idx, e, _p in eligible)
    by_model: dict[str, tuple[int, Entry, Path]] = {}
    for idx, entry, path in eligible:
        if scorer_version_of(entry) != latest_version:
            continue
        current = by_model.get(entry.model_name)
        key = (1 if entry.confirmed else 0, entry.score, idx)
        if current is None or key > (
            1 if current[1].confirmed else 0,
            current[1].score,
            current[0],
        ):
            by_model[entry.model_name] = (idx, entry, path)

    ranked = sorted(
        by_model.values(),
        key=lambda item: (-item[1].score, item[1].model_name),
    )
    parents: list[ParentModel] = []
    for _idx, entry, path in ranked:
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not source.strip():
            continue
        candidate = ParentModel(entry=entry, source_path=path, source=source)
        if (
            distinct_niches
            and parents
            and candidate.niche == parents[0].niche
        ):
            continue
        parents.append(candidate)
        if len(parents) == 2:
            break

    if len(parents) < 2:
        if distinct_niches and len(parents) == 1:
            raise ValueError(
                "need scored models from at least 2 distinct niches to "
                f"cross-breed (every eligible model for scorer v{latest_version} "
                f"is in {parents[0].niche})"
            )
        raise ValueError(
            f"need at least 2 distinct scored models with source code to "
            f"cross-breed (found {len(parents)} for scorer v{latest_version})"
        )
    return parents[0], parents[1]


def _middle_outline(
    source: str, start_line: int, end_line: int, max_chars: int
) -> list[str]:
    """AST summary of top-level classes and functions inside omitted lines."""
    if max_chars <= 80 or end_line <= start_line:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    outline: list[str] = []
    used = 0
    for node in tree.body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        lineno = getattr(node, "lineno", 0)
        end_lineno = getattr(node, "end_lineno", lineno) or lineno
        if end_lineno < start_line or lineno > end_line:
            continue
        kind = "class" if isinstance(node, ast.ClassDef) else "def"
        doc = ast.get_docstring(node) or ""
        first_doc = " ".join(doc.splitlines()[0].split())[:90] if doc else ""
        methods = ""
        if isinstance(node, ast.ClassDef):
            names = [
                child.name
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not child.name.startswith("__")
            ][:8]
            if names:
                methods = f" methods=[{', '.join(names)}]"
        line = f"#   L{lineno}-{end_lineno}: {kind} {node.name}{methods}"
        if first_doc:
            line += f" — {first_doc}"
        if used + len(line) + 1 > max_chars:
            outline.append("#   ... (more omitted definitions)")
            break
        outline.append(line)
        used += len(line) + 1
    return outline


def excerpt_source(source: str, max_chars: int) -> str:
    """Return `source` verbatim when within `max_chars`, else head + outline + tail.

    Keeping the top (imports, constants, feature encoders), an AST outline of
    omitted middle definitions, and the bottom (`@register_model` class,
    `SEARCH_SPACE`, `fit`, `predict`) preserves the full architecture even for
    multi-thousand-line models while staying within prompt and argv budgets.
    """
    if max_chars <= 0 or len(source) <= max_chars:
        return source

    lines = source.splitlines(keepends=True)
    outline_budget = min(2500, max(0, int(max_chars * 0.12)))
    code_budget = max(2, max_chars - outline_budget)
    head_budget = max(1, int(code_budget * 0.55))
    tail_budget = max(1, code_budget - head_budget)

    head_lines: list[str] = []
    head_len = 0
    for line in lines:
        if head_lines and head_len + len(line) > head_budget:
            break
        if len(line) > head_budget and not head_lines:
            break
        head_lines.append(line)
        head_len += len(line)

    tail_lines: list[str] = []
    tail_len = 0
    for line in reversed(lines[len(head_lines) :]):
        if tail_lines and tail_len + len(line) > tail_budget:
            break
        if len(line) > tail_budget and not tail_lines:
            break
        tail_lines.append(line)
        tail_len += len(line)
    tail_lines.reverse()

    if not head_lines and not tail_lines:
        omitted_chars = max(0, len(source) - head_budget - tail_budget)
        marker = (
            f"\n\n# ... [omitted {omitted_chars:,} chars of middle "
            "implementation to fit prompt budget] ...\n\n"
        )
        return source[:head_budget] + marker + source[-tail_budget:]

    omitted_start = len(head_lines)
    omitted_end = len(lines) - len(tail_lines)
    if omitted_start >= omitted_end:
        return source
    omitted_lines = omitted_end - omitted_start
    omitted_chars = sum(len(line) for line in lines[omitted_start:omitted_end])
    outline = _middle_outline(
        source, omitted_start + 1, omitted_end, outline_budget
    )
    marker_lines = [
        f"# ... [omitted lines {omitted_start + 1}-{omitted_end} "
        f"({omitted_lines} lines, {omitted_chars:,} chars) to fit prompt budget] ..."
    ]
    if outline:
        marker_lines.append("# Definitions in the omitted middle:")
        marker_lines.extend(outline)
    marker = "\n\n" + "\n".join(marker_lines) + "\n\n"
    head_text = "".join(head_lines).rstrip("\n")
    tail_text = "".join(tail_lines).lstrip("\n")
    return f"{head_text}{marker}{tail_text}"


def format_strata(strata: Mapping[str, Any] | None) -> str:
    """Compact per-source and per-heavy-atom breakdown for one model."""
    if not strata:
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for group in ("source", "heavy_atoms", *sorted(strata.keys())):
        if group in seen or group not in strata:
            continue
        seen.add(group)
        buckets = strata.get(group)
        if not isinstance(buckets, Mapping) or not buckets:
            continue
        bits: list[str] = []
        for bucket, values in buckets.items():
            if not isinstance(values, Mapping):
                continue
            top5 = values.get("top5_2d", values.get("top5", 0.0))
            top1 = values.get("top1_2d", values.get("top1"))
            tanimoto = values.get("mean_best_of_5_tanimoto")
            n = values.get("n_spectra")
            piece = f"{bucket}: top5_2d={float(top5):.3f}"
            if top1 is not None:
                piece += f" top1_2d={float(top1):.3f}"
            if tanimoto is not None:
                piece += f" tanimoto={float(tanimoto):.3f}"
            if n is not None:
                piece += f" (n={int(n)})"
            bits.append(piece)
        if bits:
            lines.append(f"  {group}: " + "; ".join(bits))
    return "\n".join(lines)


def _strata_comparison(
    parent_a: ParentModel, parent_b: ParentModel
) -> list[str]:
    """Highlight where each parent leads on shared source/size strata."""
    strata_a = parent_a.entry.strata or {}
    strata_b = parent_b.entry.strata or {}
    if not strata_a or not strata_b:
        return []
    lines: list[str] = []
    for group in ("source", "heavy_atoms"):
        buckets_a = strata_a.get(group)
        buckets_b = strata_b.get(group)
        if not isinstance(buckets_a, Mapping) or not isinstance(buckets_b, Mapping):
            continue
        for bucket in buckets_a:
            if bucket not in buckets_b:
                continue
            va = buckets_a[bucket]
            vb = buckets_b[bucket]
            if not isinstance(va, Mapping) or not isinstance(vb, Mapping):
                continue
            sa = float(va.get("top5_2d", va.get("top5", 0.0)))
            sb = float(vb.get("top5_2d", vb.get("top5", 0.0)))
            diff = sa - sb
            if abs(diff) < 1e-4:
                leader = "tie"
            elif diff > 0:
                leader = f"{parent_a.model_name} +{diff:.3f}"
            else:
                leader = f"{parent_b.model_name} +{-diff:.3f}"
            lines.append(
                f"  {group}/{bucket}: {parent_a.model_name}={sa:.3f} vs "
                f"{parent_b.model_name}={sb:.3f} ({leader})"
            )
    return lines


def _mol_key(smiles: str) -> str:
    return skeleton(smiles) or canonical_smiles(smiles) or smiles


def prediction_complementarity(
    parent_a: ParentModel,
    parent_b: ParentModel,
    root: Path | None = None,
) -> str:
    """Summarise how often both parents disagree when saved guesses exist."""
    raw_a = parent_a.entry.predictions_path
    raw_b = parent_b.entry.predictions_path
    if not raw_a or not raw_b:
        return ""
    path_a = resolve_prediction_path(raw_a, root)
    path_b = resolve_prediction_path(raw_b, root)
    if not (path_a.is_file() and path_b.is_file()):
        return ""
    try:
        preds_a = load_predictions(path_a)
        preds_b = load_predictions(path_b)
    except (OSError, json.JSONDecodeError, KeyError, ValueError):
        return ""

    shared = [rid for rid in preds_a if rid in preds_b]
    if not shared:
        return ""
    both_answered = 0
    top1_differ = 0
    top5_disjoint = 0
    for rid in shared:
        ca = preds_a[rid]
        cb = preds_b[rid]
        if not ca or not cb:
            continue
        both_answered += 1
        ka = [_mol_key(c.smiles) for c in ca]
        kb = [_mol_key(c.smiles) for c in cb]
        if ka[0] != kb[0]:
            top1_differ += 1
        if not (set(ka) & set(kb)):
            top5_disjoint += 1
    if not both_answered:
        return ""
    return (
        f"  Across {both_answered} shared answered spectra: "
        f"top-1 guesses differ on {top1_differ / both_answered * 100:.1f}%, "
        f"and top-5 lists have zero overlap on "
        f"{top5_disjoint / both_answered * 100:.1f}%."
    )


def format_crossover_prompt(
    parents: tuple[ParentModel, ParentModel],
    *,
    max_code_chars: int = DEFAULT_MAX_CODE_CHARS,
    root: Path | None = None,
) -> str:
    """Format both parent models' scores, strata and code for the researcher."""
    parent_a, parent_b = parents
    parts: list[str] = [
        "### Parent comparison",
        f"  Parent 1: {parent_a.model_name} "
        f"({' x '.join(parent_a.niche or ('?', '?', '?'))}) — "
        f"objective={parent_a.score:.4f} | {metrics_line(parent_a.entry)}",
        f"  Parent 2: {parent_b.model_name} "
        f"({' x '.join(parent_b.niche or ('?', '?', '?'))}) — "
        f"objective={parent_b.score:.4f} | {metrics_line(parent_b.entry)}",
    ]
    comparison = _strata_comparison(parent_a, parent_b)
    if comparison:
        parts += ["", "Strata comparison (where each parent is stronger):"]
        parts.extend(comparison)
    overlap = prediction_complementarity(parent_a, parent_b, root=root)
    if overlap:
        parts += ["", "Saved-guess disagreement:", overlap]

    for index, parent in enumerate(parents, start=1):
        entry = parent.entry
        niche_str = " x ".join(entry.niche or ("?", "?", "?"))
        parts += [
            "",
            f"### Parent {index}: {entry.model_name}",
            f"Niche: {niche_str}",
            f"Scores: objective={entry.score:.4f} | {metrics_line(entry)}",
            f"Hypothesis: {entry.hypothesis}",
        ]
        if entry.notes:
            parts.append(f"Notes: {entry.notes}")
        if entry.hyperparameters:
            parts.append(
                "Tuned hyperparameters: "
                + json.dumps(entry.hyperparameters, sort_keys=True)
            )
        strata_text = format_strata(entry.strata)
        if strata_text:
            parts += ["Strata:", strata_text]
        excerpt = excerpt_source(parent.source, max_code_chars)
        parts += [
            f"Source ({parent.source_path.name}):",
            "```python",
            excerpt.rstrip("\n"),
            "```",
        ]
    return "\n".join(parts)


def crossover_notes(parents: tuple[ParentModel, ParentModel]) -> str:
    """Short lineage tag recorded in the notebook's `notes` field."""
    return f"crossover of {parents[0].model_name} + {parents[1].model_name}"


__all__ = [
    "DEFAULT_COMPACT_CODE_CHARS",
    "DEFAULT_MAX_CODE_CHARS",
    "ParentModel",
    "crossover_notes",
    "excerpt_source",
    "format_crossover_prompt",
    "format_strata",
    "prediction_complementarity",
    "resolve_model_source",
    "select_parents",
]
