"""Role definitions: what each Needle process is, and why it is separate.

The split is not a style preference. `needle_init` / `needle_complete` are
process-global and a loaded `.cact` can never be unloaded, so a role is
exactly "one weight set plus one toolset in one process". The 28 MB session is
what makes running five of them unremarkable.

The confidence column is the part that catches people out: fine-tuning does
not update the confidence head, so only the *base* roles can carry the gate.
That is why the router and the verifier are base and always will be.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .contracts import (Commitment, InvoiceRecord, MailQuery, NoteWrite, Route,
                        Verdict, to_needle_schema)  # noqa: F401
from .protocol import WorkerSpec

ROUTE = "route"
PLAN = "plan"
EXTRACT_COMMITMENT = "extract_commitment"
EXTRACT_INVOICE = "extract_invoice"
VERIFY = "verify"
ACT = "act"

# Kept as the default extraction role so callers have one obvious name.
EXTRACT = EXTRACT_COMMITMENT
EXTRACT_ROLES = (EXTRACT_COMMITMENT, EXTRACT_INVOICE)


@dataclass
class RoleDef:
    name: str
    contracts: list[type]
    system: str = ""
    weights: str | None = None
    replicas: int = 1
    calibrated: bool = True          # true only while weights is None
    max_new_tokens: int = 192
    query_max: int | None = None     # None -> the pool-wide default

    def __post_init__(self) -> None:
        self.calibrated = self.weights is None

    def schemas(self) -> list[dict]:
        return [to_needle_schema(c) for c in self.contracts]

    def to_spec(self, *, engine_impl: str = "auto",
                tool_index_dir: str | Path | None = None,
                extra_tools: list[dict] | None = None) -> WorkerSpec:
        tools = self.schemas() + list(extra_tools or [])
        index_path = None
        if tool_index_dir:
            index_path = str(Path(tool_index_dir) / f"{self.name}.idx")
        return WorkerSpec(
            role=self.name, tools=tools, system=self.system, weights=self.weights,
            tool_index_path=index_path, engine_impl=engine_impl,
            max_new_tokens=self.max_new_tokens,
        )


def system_facts(*, today: str, locale: str = "en-IN", device: str = "desktop",
                 user: str = "", assistant: str = "", minimal: bool = False) -> str:
    """Needle's system turn carries *facts*, never instructions -- the docs are
    explicit that instructions placed there do not steer the model. The `date:`
    fact is what licenses "tomorrow at 7" becoming an absolute time; without it
    the human phrase passes through verbatim, which is usually what you want.
    """
    if minimal:
        # Roles whose single tool nearly fills the pinned budget get only the
        # fact that actually changes behaviour: `date:` is what licenses
        # "last March" becoming an absolute range.
        return f"date: {today}"
    parts = [f"date: {today}", f"locale: {locale}", f"device: {device}"]
    if user:
        parts.append(f"user: {user}")
    if assistant:
        parts.append(f"assistant: {assistant}")
    return "; ".join(parts)


def default_roles(*, today: str, models_dir: str | Path | None = None,
                  user: str = "", tuned: bool = False) -> dict[str, RoleDef]:
    """The five shipped roles.

    `tuned=False` (the default) runs everything on base weights, which is the
    right starting point: base weights carry the calibrated confidence head,
    and grammar-constrained schemas get you a long way before any fine-tuning.
    Turn tuning on per role once you have an eval suite that proves it helped.
    """
    models = Path(models_dir) if models_dir else None
    facts = system_facts(today=today, user=user, assistant="assistant")
    lean = system_facts(today=today, minimal=True)

    def weights(filename: str) -> str | None:
        if not tuned or models is None:
            return None
        path = models / filename
        return str(path) if path.exists() else None

    return {
        ROUTE: RoleDef(
            name=ROUTE, contracts=[Route], system=facts,
            weights=None,                     # never tuned: this is a gate signal
            replicas=1, max_new_tokens=96,
        ),
        PLAN: RoleDef(
            # mail_query pins 141 tokens on its own, so this role gets the lean
            # system turn -- see budget.Budget for the arithmetic.
            name=PLAN, contracts=[MailQuery], system=lean,
            weights=weights("mailquery.cact"), replicas=2, max_new_tokens=192,
        ),
        # Commitment and InvoiceRecord together pin 251 tokens against a 150
        # cap, so they are two roles rather than one. This is the rule from
        # budget.check_role applied: when a role does not fit, split it, do not
        # shave the schemas that make the grammar useful.
        EXTRACT_COMMITMENT: RoleDef(
            name=EXTRACT_COMMITMENT, contracts=[Commitment], system=lean,
            weights=weights("records.cact"), replicas=1, max_new_tokens=224,
        ),
        EXTRACT_INVOICE: RoleDef(
            name=EXTRACT_INVOICE, contracts=[InvoiceRecord], system=lean,
            weights=weights("records.cact"), replicas=1, max_new_tokens=224,
        ),
        VERIFY: RoleDef(
            # No date or locale here on purpose: the verifier judges whether a
            # call is supported by evidence, which no environment fact bears on.
            # Dropping them buys the window back for the evidence itself.
            name=VERIFY, contracts=[Verdict], system="",
            weights=None,                     # never tuned: the only calibrated head left
            # verdict pins only ~91 tokens, so the verifier can afford a longer
            # input -- it carries the candidate call and the evidence digest.
            replicas=2, max_new_tokens=96, query_max=100,
        ),
        ACT: RoleDef(
            name=ACT, contracts=[NoteWrite], system=lean,
            weights=weights("actions.cact"), replicas=1, max_new_tokens=320,
        ),
    }


def verify_prompt(query: str, call: dict, evidence: list[dict]) -> str:
    """The verifier's input: a *discriminative* problem, not the same
    generative one the planner solved.

    Three deliberate differences from the planner's turn -- different weights
    (base vs tuned), different task shape (judge vs produce), and a different
    view of the world (it sees the retrieved evidence, which the planner never
    did). Without all three the two Needles make correlated errors and the
    second one buys almost nothing.

    Kept deliberately short: verdict pins ~91 tokens, so this whole string has
    to land inside the query budget. Every field is clipped, and only the top
    two pieces of evidence are shown -- a verifier that needs ten of them is
    being asked the wrong question.
    """
    import json

    args = json.dumps(call.get("arguments") or {}, separators=(",", ":"))[:110]
    ev = "; ".join(
        f"{e.get('from', '?')} {e.get('date', '?')}" for e in evidence[:2]) or "none"
    return f"ask: {query[:70]}\ncall: {args}\nfound: {ev[:60]}"
