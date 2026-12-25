"""The researcher: whatever proposes the next experiment.

Three implementations:

  * `GeminiResearcher` — the Gemini REST API. Set GEMINI_API_KEY (a free key
    from https://aistudio.google.com/apikey, or a paid key funded by the $10
    monthly Google Cloud credit that comes with Google AI Pro, which is what
    unlocks the bigger models such as Neon).
  * `AntigravityResearcher` — the Antigravity CLI (`agy`), signed in with a
    Google account. This is the path that uses a Google AI Pro subscription
    itself rather than an API key: `agy login --no-browser` once, then the
    loop calls `agy -p` for each proposal. It has to run on a machine where
    that sign-in lives.
  * `ScriptedResearcher` — no key, no network. Works through a seed idea bank
    so the loop can be developed and tested offline, and so a run never stalls
    when the free quota is used up.

Both return a `Proposal`: a hypothesis in one sentence, a model name, the
niche it belongs in, and the Python source of the model.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field as dataclass_field, fields
from pathlib import Path
from typing import Protocol

from . import guardrails
from ..chem import sanity

# Flash-family models are the ones the free tier serves.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
# What the Antigravity CLI calls the model. Pro plans unlock the larger ones.
DEFAULT_AGY_MODEL = "gemini-4-neon"
# One proposal is a whole model, so the CLI thinks for a long time: three
# of five runs died on a 600 s limit before this was raised.
DEFAULT_AGY_TIMEOUT = 2400.0
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


@dataclass
class Proposal:
    hypothesis: str
    model_name: str
    code: str
    niche: tuple[str, str, str]
    notes: str = ""
    researcher: str = "unknown"


@dataclass
class Context:
    """What the researcher is told before it proposes."""

    leaderboard: str
    niches: str
    recent: str
    idea: str | None
    explore: bool
    inputs: list[str]
    outputs: list[str]
    already_used_names: list[str]
    #: Niches with a scored model, worst first, and grid cells never tried.
    #: Both were computed and then thrown away before every exploration run.
    weakest: str = "  nothing scored yet"
    untried: list[str] = dataclass_field(default_factory=list)

    def as_prompt(self) -> str:
        parts = [
            "You are the researcher on a project that predicts a molecule's "
            "structure from its 1H NMR spectrum. You propose ONE experiment at "
            "a time and write the model yourself.",
            "",
            "## The one thing you cannot do",
            ZERO_FLOOR,
            "",
            "## Where things stand",
            self.leaderboard,
            "",
            "## Best model in each niche",
            self.niches,
            "",
            "## The last few runs",
            self.recent,
            "",
            "## How you are scored",
            SCORING,
            "",
            "## The contract your model must satisfy",
            MODEL_CONTRACT,
            "",
            "## The data you are given, field by field",
            schema_text(),
            "",
            "## Chemistry your candidates cannot break",
            sanity.rules_text(),
            "",
            "## What gets your code rejected",
            guardrails.rules_text(),
            "",
            f"Input representations available: {', '.join(self.inputs)}",
            f"Output representations available: {', '.join(self.outputs)}",
            f"Names already used (pick a new one): {', '.join(self.already_used_names) or 'none'}",
            "",
        ]
        if self.idea:
            parts += [
                "## The idea you must work on",
                "This came from the project's owner, who is a chemist, not an "
                "ML researcher. Turn it into a concrete model. Stay close to "
                "what he asked for.",
                "",
                self.idea,
                "",
            ]
        elif self.explore:
            parts += [
                "## This run must explore",
                "Every fifth run goes to an empty or weak niche. Pick a "
                "combination of input representation, output representation "
                "and model family that has not been tried, or one whose best "
                "score is poor, and try something genuinely different there.",
                "",
                "Weakest niches that have a scored model:",
                self.weakest,
                "",
                "Grid cells never tried at all:",
                "\n".join(f"  {cell}" for cell in self.untried) or "  none left",
                "",
            ]
        parts += [
            "## Answer format",
            "Reply with one JSON object and nothing else:",
            textwrap.dedent(
                """\
                {
                  "hypothesis": "one sentence: what you expect and why",
                  "model_name": "snake_case_name",
                  "input_representation": "one of the available inputs",
                  "output_representation": "one of the available outputs",
                  "family": "short label, e.g. generative, transformer, gnn, rules",
                  "notes": "anything the notebook should remember",
                  "code": "the complete Python module"
                }"""
            ),
        ]
        return "\n".join(parts)


ZERO_FLOOR = textwrap.dedent(
    """\
    No molecule in the frozen test set appears in the training data: their
    InChIKey skeletons were removed from it. So a model that can only return
    molecules it has seen scores exactly 0% top-5, however well it ranks them,
    and no amount of tuning changes that. Retrieval, nearest-neighbour and
    frequency models are the floor, not a direction.

    A model has to be able to emit a molecule nobody showed it. The best
    best-of-5 similarity so far came from a retrieval model, which is why the
    leaderboard looks the way it does: treat similarity as a tie-break between
    generative models, not as a reason to retrieve.
    """
)


SCORING = textwrap.dedent(
    """\
    One run is scored once, on the frozen test set, by src/nmr/eval/evaluate.py.
    What it ranks you on:

      top5_2d   the true molecule among your five, compared on 2D connectivity
                (the first InChIKey block). This is the number that matters.
                Stereochemistry is scored separately as top5 and nobody expects
                you to get it from a 1D proton spectrum.
      tie-break best-of-5 ECFP4 similarity on the spectra you answered,
                multiplied by the share of your candidates that have the given
                molecular formula, and by the square root of your coverage.

    So similarity bought by returning wrong-formula look-alikes is worth
    nothing: the formula is given to you and a candidate that does not match it
    is not a candidate. Abstaining does not break the tie-break either — it is
    measured over the spectra you answered — but answering almost nothing does.

    The scorer caps your answer at top_k and clips your probabilities itself,
    so returning 500 candidates or a probability of 1.01 gains you nothing.
    Calibration (ece, brier) is reported and is NOT part of the ranking.

    Two more, both about the chemistry filter: sane_candidate_rate, the share
    of your candidates that survived it, and filter_reasons, which rule deleted
    the rest. A deleted candidate is not a near miss, it is a wasted place out
    of five; the tie-break is multiplied by sane_candidate_rate.

    integration_consistent is reported next to integration_consistent_ceiling,
    the same figure for the test set's own true molecules. That ceiling is 0.61
    on this data, so 0.62 is a perfect score there, not a bad one: half the
    frozen test set reports one line per proton environment instead of one per
    proton. Do not try to raise it.

    Also reported, and worth watching: novel_candidate_rate, the share of your
    candidates that are molecules absent from the training set. A retrieval
    model sits at 0.00 there and can never score above 0% top-5. Scores are
    reported split by dataset source and by heavy-atom count too, because a
    small-molecule model and a thirty-atom model are different problems.
    """
)


MODEL_CONTRACT = textwrap.dedent(
    """\
    Your module must contain exactly this shape:

        from nmr.models.base import BaseModel, Candidate, normalise
        from nmr.registry import register_model

        @register_model("your_name")
        class YourModel(BaseModel):
            input_representation = "peak_set"
            output_representation = "smiles"
            family = "transformer"

            def __init__(self, **hyperparameters): ...

            # search space for the inner tuning loop, optional:
            SEARCH_SPACE = {"learning_rate": ("log_float", 1e-5, 1e-2),
                            "hidden": ("int", 32, 512)}

            def fit(self, records):   # records: Iterable[nmr.data.schema.Record]
                return self

            def predict(self, spectrum, top_k=5):
                # spectrum: nmr.data.schema.Spectrum (peaks, molecular_formula,
                # solvent, field_mhz). Return up to top_k Candidate(smiles,
                # probability) through normalise().
                return normalise([...], top_k)

    It must train on a CPU in a few minutes. There is no GPU in the loop's
    container.
    """
)


#: Notes on fields whose name does not say what they are. Keyed by
#: "Class.field"; anything not listed is shown with its type alone.
_FIELD_NOTES = {
    "Peak.shift": "centre of the signal in ppm",
    "Peak.n_h": "the INTEGRATION, in protons. This is the proton count — "
                "there is no field called integral, intensity or area. None "
                "means the dataset did not report one; do not read that as 0",
    "Peak.multiplicity": 'one of s, d, t, q, dd, dt, td, ddd, m, or None. '
                         "About half the frozen test set (NMRShiftDB2) has "
                         "None here and an empty j_values",
    "Peak.j_values": "coupling constants in Hz, 0 to 3 of them",
    "Peak.width": "half-width of the reported range in ppm, 0.0 when the peak "
                  "was reported as a single shift",
    "Spectrum.molecular_formula": "given to the model; it is a hard "
                                  "constraint, not a hint",
    "Spectrum.raw_intensities": "None for every experimental record built so "
                                "far; do not rely on it",
    "Record.smiles": "THE ANSWER. Present on training records only. The "
                     "spectrum you are asked to predict from carries nothing "
                     "about it beyond the formula",
}


def schema_text() -> str:
    """The exact fields of Peak, Spectrum and Record, written out.

    Generated from the dataclasses themselves, so the prompt cannot describe a
    field the code does not have. The best model yet written guessed seven
    names for the integration (integral, intensity, integration, n_protons,
    num_protons, area, height), found none of them, missed `peak.n_h`, and
    silently scored every spectrum with its integration thrown away.
    """
    from ..data.schema import Peak, Record, Spectrum

    lines: list[str] = []
    for cls in (Peak, Spectrum, Record):
        head = (cls.__doc__ or "").strip().splitlines()[0]
        lines.append(f"{cls.__name__} — {head}")
        for f in fields(cls):
            note = _FIELD_NOTES.get(f"{cls.__name__}.{f.name}")
            type_name = f.type if isinstance(f.type, str) else getattr(
                f.type, "__name__", str(f.type))
            lines.append(f"    {f.name}: {type_name}"
                         + (f"  # {note}" if note else ""))
        lines.append("")
    lines += [
        "Spectrum.total_h is a property: the reported integrations summed.",
        "Record.molecular_formula is a property forwarding to the spectrum's.",
        "A peak list is a tuple, ordered as the dataset reported it, which is",
        "not always by shift. Sort it yourself if order matters.",
    ]
    return "\n".join(lines)


class Researcher(Protocol):
    name: str

    def propose(self, context: Context) -> Proposal:
        ...


# --------------------------------------------------------------------------
# Gemini, free tier
# --------------------------------------------------------------------------

class GeminiResearcher:
    """Calls the Gemini REST API. Retries on the free tier's rate limit."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get(
            "GOOGLE_API_KEY"
        )
        if not self.api_key:
            raise RuntimeError(
                "no Gemini API key: set GEMINI_API_KEY (free key from "
                "https://aistudio.google.com/apikey), or run the loop with "
                "--researcher scripted"
            )
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = f"gemini:{model}"

    def propose(self, context: Context) -> Proposal:
        text = self.generate(context.as_prompt())
        data = _extract_json(text)
        return Proposal(
            hypothesis=str(data.get("hypothesis", "")).strip(),
            model_name=_safe_name(data.get("model_name", "gemini_model")),
            code=str(data.get("code", "")),
            niche=(
                str(data.get("input_representation", "unknown")),
                str(data.get("output_representation", "unknown")),
                str(data.get("family", "unknown")),
            ),
            notes=str(data.get("notes", "")),
            researcher=self.name,
        )

    def generate(self, prompt: str) -> str:
        """One answer to one prompt. The loop asks for a model with it; a
        harness run asks for a change to the machinery."""
        body = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.9,
                    "maxOutputTokens": 32768,
                    "responseMimeType": "application/json",
                },
            }
        ).encode()
        url = GEMINI_ENDPOINT.format(model=self.model)
        delay = 5.0
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.api_key,
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read())
                candidates = payload.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"Gemini returned no candidates: {payload}")
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(part.get("text", "") for part in parts)
            except urllib.error.HTTPError as error:  # 429 = free-tier quota
                last_error = error
                if error.code not in (429, 500, 503):
                    detail = error.read().decode(errors="replace")[:500]
                    raise RuntimeError(f"Gemini HTTP {error.code}: {detail}") from error
                time.sleep(delay)
                delay *= 2
            except urllib.error.URLError as error:
                last_error = error
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"Gemini unreachable after {self.max_retries} tries: {last_error}")


# --------------------------------------------------------------------------
# Antigravity CLI: a Google AI Pro subscription, used headlessly
# --------------------------------------------------------------------------

class AntigravityResearcher:
    """Runs `agy -p` once per proposal.

    `agy` signs in with a Google account rather than an API key, so a Google
    AI Pro subscription pays for the calls and Pro-only models (Neon, Carbon)
    become available. Sign in once on the machine that will run the loop:

        agy login --no-browser     # prints a URL; paste the code back
        agy login --status         # exit code 0 once it is signed in

    After that `agy -p "..."` is non-interactive and needs no browser. Quota
    is per five-hour window with a weekly cap, and the CLI exits with code 3
    when it runs out; the loop treats that as "come back later" rather than as
    a failure.
    """

    #: `agy`'s exit code for a quota error.
    QUOTA_EXIT_CODE = 3

    def __init__(
        self,
        model: str = DEFAULT_AGY_MODEL,
        binary: str = "agy",
        timeout: float = DEFAULT_AGY_TIMEOUT,
    ) -> None:
        self.model = model
        self.binary = binary
        self.timeout = timeout
        self.name = f"antigravity:{model}"
        self._signed_in = False

    def check_login(self) -> bool:
        import subprocess

        if self._signed_in:  # it was checked before the first proposal
            return True
        try:
            done = subprocess.run(
                [self.binary, "login", "--status"],
                capture_output=True, timeout=60, check=False,
            )
        except FileNotFoundError:
            raise RuntimeError(
                f"{self.binary} is not installed. Install the Antigravity CLI, "
                "or run with --researcher gemini and a GEMINI_API_KEY."
            ) from None
        self._signed_in = done.returncode == 0
        return self._signed_in

    def generate(self, prompt: str) -> str:
        """One `agy -p` call. The loop asks for a model with it; a harness run
        asks for a change to the machinery."""
        import subprocess

        if not self.check_login():
            raise RuntimeError(
                f"{self.binary} is not signed in. Run `{self.binary} login "
                "--no-browser` on this machine first."
            )
        try:
            done = subprocess.run(
                [self.binary, "-p", prompt, "--model", self.model,
                 "--output-format", "text"],
                capture_output=True, text=True, timeout=self.timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            # Never let the command and its prompt into the message: the
            # notebook keeps it, the next prompt quotes the notebook, and the
            # prompt doubles with every failure.
            raise ResearcherFailed(
                f"{self.binary} did not answer within {self.timeout:.0f}s"
            ) from None
        if done.returncode == self.QUOTA_EXIT_CODE:
            raise QuotaExhausted(
                f"{self.name} is out of quota for this window: "
                f"{_tail(done.stderr)}"
            )
        if done.returncode != 0:
            raise ResearcherFailed(
                f"{self.binary} exited {done.returncode}: {_tail(done.stderr)}"
            )
        return done.stdout

    def propose(self, context: Context) -> Proposal:
        answer = self.generate(context.as_prompt())
        try:
            data = _extract_json(answer)
        except (json.JSONDecodeError, ValueError):
            raise ResearcherFailed(
                f"{self.binary} did not answer with JSON: {_tail(answer)}"
            ) from None
        return Proposal(
            hypothesis=str(data.get("hypothesis", "")).strip(),
            model_name=_safe_name(data.get("model_name", "agy_model")),
            code=str(data.get("code", "")),
            niche=(
                str(data.get("input_representation", "unknown")),
                str(data.get("output_representation", "unknown")),
                str(data.get("family", "unknown")),
            ),
            notes=str(data.get("notes", "")),
            researcher=self.name,
        )


class QuotaExhausted(RuntimeError):
    """Raised when the researcher has no quota left in this window."""


class ResearcherFailed(RuntimeError):
    """The researcher gave nothing usable. The message is short on purpose:
    it is stored in the notebook and read back in the next prompt."""


def _tail(text: str, limit: int = 200) -> str:
    """The last line or two of a command's output, on one line."""
    cleaned = " ".join((text or "").split())
    return cleaned[-limit:] if cleaned else "(no output)"


# --------------------------------------------------------------------------
# Offline fallback
# --------------------------------------------------------------------------

class ScriptedResearcher:
    """Works through a bank of experiments written by hand.

    It exists so the loop can be tested without a key or a quota, and so an
    unattended run has something to do when Gemini is unreachable.
    """

    name = "scripted"
    #: It cannot read an idea, so the loop keeps Adrien's ideas for a real
    #: researcher instead of ticking them off against a canned model.
    consumes_ideas = False

    def __init__(self, bank: str | Path | None = None) -> None:
        self.bank = Path(bank) if bank else Path(__file__).resolve().parent / "seed_models"

    def available(self) -> list[Path]:
        return sorted(self.bank.glob("*.py")) if self.bank.is_dir() else []

    def propose(self, context: Context) -> Proposal:
        for path in self.available():
            name = path.stem
            if name in set(context.already_used_names):
                continue
            source = path.read_text()
            return Proposal(
                hypothesis=_docstring_first_line(source) or f"try {name}",
                model_name=name,
                code=source,
                niche=_declared_niche(source),
                notes=f"from the seed bank ({path.name})",
                researcher=self.name,
            )
        raise RuntimeError(
            "the seed bank is used up; set GEMINI_API_KEY and run with "
            "--researcher gemini"
        )


def _docstring_first_line(source: str) -> str | None:
    match = re.search(r'"""(.*?)(?:\n|""")', source, flags=re.S)
    return match.group(1).strip() if match else None


def _declared_niche(source: str) -> tuple[str, str, str]:
    def find(attribute: str, default: str) -> str:
        match = re.search(rf'{attribute}\s*=\s*"([^"]+)"', source)
        return match.group(1) if match else default

    return (
        find("input_representation", "unknown"),
        find("output_representation", "unknown"),
        find("family", "unknown"),
    )


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", str(name).lower()).strip("_")
    return cleaned or "unnamed_model"


def build_researcher(kind: str, model: str | None = None,
                     timeout: float | None = None) -> Researcher:
    """kind: gemini | antigravity | scripted | auto.

    "auto" prefers a signed-in Antigravity CLI (which spends a Google AI Pro
    subscription), then an API key, then the offline seed bank."""
    if kind == "gemini":
        return GeminiResearcher(model=model or DEFAULT_GEMINI_MODEL)
    if kind == "antigravity":
        return AntigravityResearcher(model=model or DEFAULT_AGY_MODEL,
                                     timeout=timeout or DEFAULT_AGY_TIMEOUT)
    if kind == "scripted":
        return ScriptedResearcher()
    if kind == "auto":
        try:
            researcher = AntigravityResearcher(
                model=model or DEFAULT_AGY_MODEL,
                timeout=timeout or DEFAULT_AGY_TIMEOUT)
            if researcher.check_login():
                return researcher
            print("  the Antigravity CLI is not signed in")
        except RuntimeError as error:
            print(f"  {error}")
        try:
            return GeminiResearcher(model=model or DEFAULT_GEMINI_MODEL)
        except RuntimeError:
            print("  no Gemini key either, falling back to the seed bank")
            return ScriptedResearcher()
    raise ValueError(f"unknown researcher {kind!r}")


__all__ = [
    "AntigravityResearcher",
    "Context",
    "DEFAULT_AGY_MODEL",
    "DEFAULT_AGY_TIMEOUT",
    "DEFAULT_GEMINI_MODEL",
    "GeminiResearcher",
    "MODEL_CONTRACT",
    "Proposal",
    "QuotaExhausted",
    "ZERO_FLOOR",
    "Researcher",
    "ResearcherFailed",
    "SCORING",
    "schema_text",
    "ScriptedResearcher",
    "build_researcher",
]
