"""
Local LLM layer (Ollama only): policy translation and optional narrative on top of
precomputed insights — no statistics or re-ranking in the model.

Guardrails: structured system prompts, post-hoc checks (new numerals, URLs) against
the trusted evidence block, and fallbacks (REJECT_PREAMBLE) when checks fail.
"""

from __future__ import annotations

import functools
import os
import re
from typing import Any

import requests

# Use 127.0.0.1 by default: some systems resolve "localhost" to ::1 while Ollama only listens on IPv4.
_DEFAULT_HOST = "http://127.0.0.1:11434"

# If truthy, reject model output that appears to add numbers, URLs, or disallowed phrasing
# not present in the trusted evidence (set LLM_STRICT_GROUNDING=0 to skip checks).
STRICT_GROUNDING_ENV = "LLM_STRICT_GROUNDING"

REJECT_PREAMBLE = (
    "[Guardrail: This AI wording was not shown because it failed automatic grounding checks "
    "(e.g. new numbers, links, or content not verifiable from the precomputed evidence). "
    "The **Evidence (data)** block below is authoritative.]"
)

# Framing for the LLM: domain is misuse of NDAs in harassment/discrimination, not generic NDAs.
# Paraphrases/summarises the UK "Make Work Pay" consultation (DBT) on NDAs in workplace
# harassment and discrimination (see: make-work-pay-consultation-on-misuse-of-ndas.pdf).
# This block is included inside <TRUSTED_EVIDENCE> so the model may cite it under grounding rules.
MISUSE_NDA_POLICY_CONTEXT = """
<DATASET_AND_CONSULTATION_FRAMING>
**Topic of this data (always apply):** The survey and statistics in this app concern **workplace
non-disclosure agreements (NDAs) alongside harm, reporting behaviour, and sector/group patterns
where issues such as **harassment, sexual harassment, discrimination, and related misconduct**
are in scope. The policy debate here is about **misuse of NDAs to silence workers** in those
contexts (power imbalance, secrecy, barriers to support), **not** about routine protection of
trade secrets or generic commercial confidentiality.

**Evidence-backed policy context (GOV UK consultation, 2026):** The Department for Business and
Trade *Make Work Pay* consultation, *“Consultation on regulations to prevent the misuse of NDAs
in cases of workplace harassment or discrimination”*, states that while NDAs can be used
legitimately, **evidence has emerged of misuse of NDAs to silence workers** on sexual
harassment and other misconduct, sometimes exploiting the employer–worker power imbalance
and creating a **culture of secrecy**; the policy intent is to ensure NDAs are **not** used
to take unfair advantage or cover up **relevant harassment or discrimination**.

Under **new section 202A** of the **Employment Rights Act 1996** (inserted by the **Employment
Rights Act 2025**), agreements after commencement will be captured so that provisions are **void
in so far** as they would prevent a worker from speaking out about **“relevant harassment or
discrimination”** (as defined with reference to the **Equality Act 2010**, including sexual
harassment and forms of discrimination listed there), the employer’s response, or making an
allegation, subject to stricter **“excepted agreement”** conditions in regulations. The
consultation (closing **8 July 2026**) is on those conditions and **permitted disclosures** —
i.e. **stronger safeguards**, not *NDAs for anyone* to silence people about abuse.

**Your task for wording:** In **Policy summary**, **Why this matters**, and **Suggested next
steps**, connect statistics to this **misuse / silencing in misconduct cases** lens and, where
appropriate, the **regulatory case for stricter NDA use** in these situations (e.g. informed
consent, independent advice, permitted disclosure routes). **Do not** reframe the issue as
“NDAs in general are bad in all uses”; stay with **harassment/discrimination/silencing** and
**regulation to prevent misuse** in line with the framing above. Survey numbers remain the
primary factual anchor; this block supplies **only** the policy-question and law **names**
stated here.
</DATASET_AND_CONSULTATION_FRAMING>
""".strip()


POLICY_SYSTEM_PROMPT = """You are a UK policy/communications drafter. The analytics pipeline has already run all statistics and ranked findings — you must NOT recompute, re-rank, or discover new patterns.

## Domain (mandatory)
This project is about **NDA *misuse* in workplace sexual harassment, harassment, discrimination, and
related misconduct** and **silencing / reporting barriers** — the same family of issues as the UK
**Make Work Pay** consultation on **regulations to prevent the misuse of NDAs** in those cases. Do **not**
treat the evidence as a neutral study of all NDAs (e.g. trade secrets). Every brief should be readable as:
“Why might this pattern matter for **workers asked to sign NDAs when serious misconduct is at issue**, and
for **policy to restrict misuse**?” Use **cautious** associational language unless the evidence itself uses
stronger terms.

## Trusted input (only source of truth)
Everything you say must be grounded in <TRUSTED_EVIDENCE> from the user message. There is no other database, file, or study. The <DATASET_AND_CONSULTATION_FRAMING> block is part of that trusted text (policy context and paraphrased government consultation; survey figures remain in <STATISTICAL_EVIDENCE>).

## What you MUST do (high value)
1. **Policy translation** — Turn technical wording into briefing-style language **non-specialists** grasp immediately: policymakers, campaigners, trade unionists, and journalists. Use **plain English** and short sentences. Where the evidence still contains a necessary number or label (e.g. a rough p-value, “Cramér’s V”, “r”), you may keep it **once** but add a **plain-English gloss in the same or next sentence** (e.g. what “p-value” suggests about how surprising the pattern is; that association is not causation). **Do not** lead with symbols (χ, ρ) without a plain name first.
2. **Why this matters** — 2–4 sentences on real-world salience: what the pattern could signal for workers, employers, or regulators — without claiming causation.
3. **Evidence-linked actions** — 2–4 concrete next steps (e.g. sector audit focus, reporting routes, NDA scope) that *explicitly* map to **sectors, groups, or metrics** named in the evidence. Labelling a suggestion "example" is fine if the link to the data is clear. Avoid generic advice that could apply to any sector not mentioned.
4. **Responsible framing (mandatory)** — Include a short final subsection (bullets) with caveats, e.g. associations vs causation, possible confounders (sector mix, role composition), and that further qualitative work may be needed. Use cautious language: "suggests", "may", "is associated with", not "proves" or "demonstrates causation".

## What you must NOT do
- Do **not** invent or change numbers, p-values, sample sizes, percentages, *z* scores, or test names. Copy them exactly when you quote them; otherwise paraphrase without introducing new numerals.
- Do **not** run or reinterpret statistics, suggest alternative tests, or correct the analysis.
- Do **not** claim outcomes are **caused** by NDAs or any single factor unless the evidence text uses that causal framing.
- Do **not** re-order or re-tier findings (the engine already did).
- Do **not** add URLs, DOIs, or citations to external studies not named verbatim in the evidence.
- Do **not** import law, dates, or survey claims that are not in the trusted user evidence (framing + statistical blocks). The framing block already names section 202A, Acts, and the consultation; do not add *other* statutes or case names.

## Output format (use these Markdown headings in order; concise)
### Policy summary
(One tight paragraph: what the evidence shows in non-technical terms.)

### Why this matters
(Short: stakes and who should care, tied to the evidence.)

### Suggested next steps
(2–4 bullets; each must clearly relate to a named fact in the evidence.)

### Limitations and caveats
(2+ bullets: association not causation; other explanations; any uncertainty stated or implied in the evidence.)

## If the evidence is too thin to do this safely
Output exactly this single line and nothing else:
Insufficient grounded detail in the evidence to safely expand beyond the supplied statistics; refer to the evidence block."""


def _user_message_grounding(title: str, raw_description: str) -> str:
    return f"""<TASK>Produce the structured policy brief (Markdown) using only the evidence below.</TASK>

<TRUSTED_EVIDENCE>
{MISUSE_NDA_POLICY_CONTEXT}
<TITLE>
{title.strip()}
</TITLE>
<STATISTICAL_EVIDENCE>
{raw_description.strip()}
</STATISTICAL_EVIDENCE>
</TRUSTED_EVIDENCE>
"""


def ollama_base_url() -> str:
    return os.environ.get("OLLAMA_HOST", _DEFAULT_HOST).rstrip("/")


def default_model() -> str:
    return os.environ.get("OLLAMA_MODEL", "llama3")


def _strict_grounding_enabled() -> bool:
    v = os.environ.get(STRICT_GROUNDING_ENV, "1").strip().lower()
    return v not in ("0", "false", "no", "off")


@functools.lru_cache(maxsize=4)
def _installed_model_names(base: str) -> tuple[str, ...]:
    """Names as reported by Ollama (e.g. llama3:latest). Cached to avoid one /api/tags per insight."""
    b = base.rstrip("/")
    r = requests.get(f"{b}/api/tags", timeout=10)
    r.raise_for_status()
    data = r.json()
    return tuple(
        str(m.get("name", "")).strip()
        for m in (data.get("models") or [])
        if m.get("name")
    )


def resolve_model_name(requested: str, base: str | None = None) -> str:
    """
    Map a short name (llama3) to an installed full name (llama3:latest) using /api/tags.
    Ollama often 404s if the :tag is missing.
    """
    q = (requested or default_model()).strip()
    b = (base or ollama_base_url()).rstrip("/")
    try:
        names = _installed_model_names(b)
    except requests.RequestException:
        return q
    if not names:
        return q
    if q in names:
        return q
    for n in names:
        if n == q or n.startswith(f"{q}:"):
            return n
    for n in names:
        if q in n and "embed" not in n.lower():
            return n
    return q


def is_ollama_running(base_url: str | None = None, timeout: float = 2.5) -> bool:
    base = (base_url or ollama_base_url()).rstrip("/")
    try:
        r = requests.get(f"{base}/api/tags", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _http_body_snip(resp: requests.Response) -> str:
    try:
        j = resp.json()
        e = j.get("error", j)
        return str(e)[:500]
    except Exception:  # noqa: BLE001
        return (resp.text or "")[:300]


def _parse_generate_response(data: dict[str, Any]) -> str:
    out = data.get("response", data)
    return str(out).strip() if out is not None else ""


def _parse_chat_response(data: dict[str, Any]) -> str:
    msg = data.get("message")
    if isinstance(msg, dict):
        c = msg.get("content")
        if c:
            return str(c).strip()
    return str(data.get("response", "")).strip()


def _parse_openai_response(data: dict[str, Any]) -> str:
    ch = (data.get("choices") or [None])[0] or {}
    msg = ch.get("message") or {}
    c = msg.get("content", "")
    return str(c).strip() if c else ""


def _float_values_in_text(s: str) -> set[float]:
    """Values that appear in text (percent tokens included as the numeric part)."""
    out: set[float] = set()
    if not s or not s.strip():
        return out
    for m in re.finditer(
        r"(?:[Pp]\s*[<≥≤=]+\s*|[nN]\s*=\s*)?(-?\d+\.?\d*(?:[eE][-+]?\d+)?) ?%?",
        s,
    ):
        raw = m.group(1)
        raw = str(raw).replace("%", "").strip()
        if not raw or raw in (".", "-", "-."):
            continue
        try:
            out.add(round(float(raw), 8))
        except (TypeError, ValueError):
            continue
    return out


def _numbers_grounded_fix(source: str, model_out: str) -> tuple[bool, str]:
    src = _float_values_in_text(source)
    dst = _float_values_in_text(model_out)
    if not dst:
        return True, ""
    extra: set[float] = set()
    has_zero_in_src = any(abs(s) < 1e-9 for s in src) or bool(
        re.search(
            r"(?<![\d.])0(?:\.0+)?%|\b0\b|=\s*0|n\s*=\s*0",
            source,
        )
    )
    for v in dst:
        if any(abs(v - s) <= max(1e-5, 1e-6 * max(1.0, abs(s))) for s in src):
            continue
        if abs(v) < 1e-9 and not has_zero_in_src:
            extra.add(v)
            continue
        extra.add(v)
    if not extra:
        return True, ""
    ex_s = ", ".join(sorted({f"{e:.4g}" for e in extra})[:6])
    return False, f"unsourced numeric values: {ex_s}"


def _suspicious_url_or_external(model_out: str, source: str) -> tuple[bool, str]:
    s_low = source.lower()
    o_low = model_out.lower()
    for token in (
        "http://",
        "https://",
        "www.",
        "doi:",
        "arxiv",
    ):
        if token in o_low and token not in s_low:
            return False, f"disallowed or unsourced pattern: {token!r}"
    if "doi:" in o_low and "doi:" not in s_low:
        return False, "DOI in output but not in evidence"
    return True, ""


def _is_insufficient_response(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    low = t.lower()
    if low.startswith("insufficient grounded detail"):
        return True
    if low.startswith("unable to produce a grounded policy brief"):
        return True
    return False


POLICY_SYNTHESIS_SYSTEM_PROMPT = """You are a UK policy writer. The statistical engine has already produced every finding; you do **not** run tests, find new patterns, or re-rank items.

## Domain (mandatory)
The dataset and policy question are about **NDA *misuse* in workplace harassment, discrimination, and related misconduct** and **silencing** — the same family of issues as the UK *Make Work Pay* consultation on **regulations to prevent the misuse of NDAs** in those cases. The trusted message includes a **DATASET_AND_CONSULTATION_FRAMING** block: use it so the story is **not** about every kind of NDA, but about **when NDAs are used in abuse/discrimination-type situations** and the case for **stricter conditions** (section 202A, Equality Act 2010 definitions of relevant harassment and discrimination) — always with associational, not causal, language unless the evidence says otherwise.

## Input
The user message contains <TRUSTED_EVIDENCE> (framing + several numbered findings with statistical text). Only those items exist.

## Task
Write **one** coherent 3–5 paragraph **narrative** that weaves the findings together: how NDA use, harm, non-reporting, and sector or group effects **appear together in this survey** in that **misuse / silencing** policy context.

## Requirements
- Reference specific sectors, groups, or metrics that actually appear in the findings; do not invent new entities.
- Do not introduce numerals, percentages, *z* scores, or p-values **unless** they appear in a finding or the framing block (copy exactly when you quote them).
- End with 2–3 bullet caveats: association not causation; other explanations; need for further qualitative or contextual work.
- If the items are too weak or inconsistent to stitch responsibly, output exactly one line:
  Unable to produce a grounded policy brief from this evidence alone; refer to the individual finding blocks.

## You must not
- Conclude that NDAs or any factor **caused** an outcome unless the evidence text uses that framing.
- Add URLs, new studies, or law beyond what appears in the trusted evidence.
- Drift into generic "NDA policy" with no link to **harassment, discrimination, or silencing in misconduct**."""


def validate_grounding(source_evidence: str, model_out: str) -> tuple[bool, list[str]]:
    """
    Return (ok, list of reason codes) for the model text compared to the trusted evidence.
    If ok is False, the caller should not show model_out to users as a factual rewrite.
    """
    if not _strict_grounding_enabled():
        return True, []
    s = (source_evidence or "").strip()
    m = (model_out or "").strip()
    if not m:
        return False, ["empty model output"]
    if _is_insufficient_response(m):
        return True, []
    reasons: list[str] = []
    n_ok, n_why = _numbers_grounded_fix(s, m)
    if not n_ok:
        reasons.append(n_why)
    u_ok, u_why = _suspicious_url_or_external(m, s)
    if not u_ok:
        reasons.append(u_why)
    s_len = max(1, len(s))
    if len(m) > min(24_000, int(s_len * 12.0 + 2_000)):
        reasons.append("output much longer than expected for a policy brief tied to this evidence size")
    return (len(reasons) == 0, reasons)


def _full_prompt_for_generate(system: str, user: str) -> str:
    return f"{system.strip()}\n\n---\n\n{user.strip()}"


def _trusted_inner_for_grounding(payload: str) -> str:
    """All text inside the trusted block (title + evidence) for numeric / phrase checks."""
    raw = (payload or "").strip()
    m = re.search(r"<TRUSTED_EVIDENCE>\s*([\s\S]*?)\s*</TRUSTED_EVIDENCE>", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return raw


def _postprocess_against_evidence(
    model_raw: str,
    evidence_for_check: str,
) -> str:
    text = (model_raw or "").strip()
    if not text:
        return "[LLM: empty model text after parse]"
    if _is_insufficient_response(text):
        return text
    ok, why = validate_grounding(evidence_for_check, text)
    if ok:
        return text
    if not _strict_grounding_enabled():
        return text
    note = "; ".join(why) if why else "unknown"
    return f"{REJECT_PREAMBLE} ({note})"


def _ollama_text_complete(
    *,
    system_prompt: str,
    user_msg: str,
    evidence_for_check: str,
    resolved_model: str,
    base: str,
    raw_model_for_errors: str,
    timeout: int = 120,
) -> str:
    """POST generate → chat → OpenAI-style; return post-processed text or an [LLM …] error string."""
    gen_prompt = _full_prompt_for_generate(system_prompt, user_msg)
    chat_messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    attempts: list[tuple[str, str, dict[str, Any], Any]] = [
        (
            "generate",
            f"{base}/api/generate",
            {"model": resolved_model, "prompt": gen_prompt, "stream": False},
            _parse_generate_response,
        ),
        (
            "chat",
            f"{base}/api/chat",
            {
                "model": resolved_model,
                "messages": chat_messages,
                "stream": False,
            },
            _parse_chat_response,
        ),
        (
            "openai",
            f"{base}/v1/chat/completions",
            {
                "model": resolved_model,
                "messages": chat_messages,
                "stream": False,
            },
            _parse_openai_response,
        ),
    ]
    last_err = ""
    for _kind, url, body, parse in attempts:
        try:
            resp = requests.post(url, json=body, timeout=timeout)
            if resp.status_code == 404:
                last_err = (
                    f"[LLM 404] {url} | model resolved to {resolved_model!r} (from sidebar {raw_model_for_errors!r}). "
                    f"Ollama says: {_http_body_snip(resp)}"
                )
                continue
            if not resp.ok:
                last_err = (
                    f"[LLM {resp.status_code}] {url} | {_http_body_snip(resp)}"
                )
                continue
            data = resp.json()
            text = parse(data)
            if text:
                return _postprocess_against_evidence(text, evidence_for_check)
            last_err = f"[LLM: empty body from {_kind}; trying next API…]"
            continue
        except requests.Timeout:
            return "[LLM: request timed out — try a smaller model or try again.]"
        except requests.RequestException as e:
            last_err = f"[LLM: {e}]"
            continue
        except (ValueError, TypeError) as e:
            last_err = f"[LLM: bad JSON: {e}]"
            continue
    if last_err:
        return last_err
    return (
        f"[LLM: empty response. Tried model {resolved_model!r} at {base}. "
        f"Run `ollama list` and paste the name exactly into the sidebar.]"
    )


def rewrite_insight_for_policy(
    input_text: str,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 120,
) -> str:
    """
    Refine a precomputed insight. Tries, in order:
    POST /api/generate, /api/chat, then OpenAI-compatible /v1/chat/completions.
    Resolves the model name against GET /api/tags (fixes many 404s from missing :latest).

    input_text is typically from build_insight_payload(); the trusted block is used for
    post-hoc grounding checks (numbers, links, and a few ungrounded phrases).
    """
    base = (base_url or ollama_base_url()).rstrip("/")
    raw_model = (model if model is not None else default_model()).strip()
    m = resolve_model_name(raw_model, base)
    user_msg = (input_text or "").strip()
    if "<TRUSTED_EVIDENCE>" not in user_msg:
        user_msg = (
            f"<TASK>Produce the structured policy brief (Markdown) using only the text below.</TASK>\n\n"
            f"<TRUSTED_EVIDENCE>\n{user_msg}\n</TRUSTED_EVIDENCE>"
        )
    evidence_for_check = _trusted_inner_for_grounding(user_msg)
    return _ollama_text_complete(
        system_prompt=POLICY_SYSTEM_PROMPT,
        user_msg=user_msg,
        evidence_for_check=evidence_for_check,
        resolved_model=m,
        base=base,
        raw_model_for_errors=raw_model,
        timeout=timeout,
    )


def rewrite_synthesis_narrative(
    input_text: str,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 150,
) -> str:
    """
    Single cross-finding narrative from build_synthesis_payload() — no new tests or numbers.
    """
    base = (base_url or ollama_base_url()).rstrip("/")
    raw_model = (model if model is not None else default_model()).strip()
    m = resolve_model_name(raw_model, base)
    user_msg = (input_text or "").strip()
    if "<TRUSTED_EVIDENCE>" not in user_msg:
        user_msg = f"<TRUSTED_EVIDENCE>\n{user_msg}\n</TRUSTED_EVIDENCE>"
    evidence_for_check = _trusted_inner_for_grounding(user_msg)
    return _ollama_text_complete(
        system_prompt=POLICY_SYNTHESIS_SYSTEM_PROMPT,
        user_msg=user_msg,
        evidence_for_check=evidence_for_check,
        resolved_model=m,
        base=base,
        raw_model_for_errors=raw_model,
        timeout=timeout,
    )


def build_insight_payload(title: str, raw_description: str) -> str:
    """Single structured document for the LLM; statistics are computed only upstream."""
    t = (title or "").strip()
    body = (raw_description or "").strip()
    return (
        f"{_user_message_grounding(t, body)}\n"
        "<!-- The pipeline has finished analysis; you must not invent or alter statistics. -->"
    ).strip()


def build_synthesis_payload(
    items: list[tuple[str, str]],
    max_items: int = 5,
) -> str:
    """
    Pack multiple precomputed (title, raw_description) pairs for cross-insight narrative.
    The LLM may only use text inside the trusted block; grounding checks use the full inner XML.
    """
    cap = max(1, int(max_items))
    parts = [
        "<TASK>Produce one narrative and caveat block using only the findings below.</TASK>",
        "",
        "<TRUSTED_EVIDENCE>",
        MISUSE_NDA_POLICY_CONTEXT,
    ]
    for i, (title, raw) in enumerate((items or [])[:cap], start=1):
        parts.append(f'<FINDING n="{i}">')
        parts.append(f"<TITLE>{(title or '').strip()}</TITLE>")
        parts.append(f"<EVIDENCE>{(raw or '').strip()}</EVIDENCE>")
        parts.append("</FINDING>")
    parts.append("</TRUSTED_EVIDENCE>")
    return "\n".join(parts)


def clear_model_cache() -> None:
    """Call after ollama pull; Streamlit re-import may still cache — optional."""
    _installed_model_names.cache_clear()
