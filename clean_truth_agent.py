import os
import re
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from pydantic import BaseModel, Field
import litellm
from litellm import completion
from tavily import TavilyClient

litellm.drop_params = True
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

INBOX_FILE = Path("inbox/request.txt")
OUTPUT_DIR = Path("verified-answers")
OUTPUT_FILE = OUTPUT_DIR / "latest.md"

STATUS_VERIFIED_PRIMARY = "VERIFIED (PRIMARY SOURCE)"
STATUS_VERIFIED_SECONDARY = "VERIFIED (SECONDARY SOURCES ONLY)"
STATUS_NEEDS_REVIEW = "NEEDS REVIEW"

# Official domains searched first. Tavily matches subdomains (e.g. www.uscis.gov).
PRIMARY_DOMAINS = [
    "uscis.gov",
    "ecfr.gov",
    "federalregister.gov",
    "justice.gov",
    "dol.gov",
    "ice.gov",
    "eeoc.gov",
    "law.cornell.edu",
]
MIN_PRIMARY_RESULTS = 2
MAX_RESULTS = 5

# Common statutory / regulatory citation shapes found in source snippets, e.g.
# "29 U.S.C. § 207", "29 C.F.R. 541.100", "Cal. Lab. Code § 226.7", "Section 12(b)", "Pub. L. 117-328".
STATUTE_PATTERNS = [
    re.compile(r"\b\d+\s+U\.?\s?S\.?\s?C\.?(?:A\.?)?\s*§*\s*\d+[\w.\-()]*"),
    re.compile(r"\b\d+\s+C\.?\s?F\.?\s?R\.?\s*(?:§|Part|pt\.)?\s*\d+[\w.\-()]*"),
    re.compile(r"\bPub(?:lic)?\.?\s+L(?:aw)?\.?\s+(?:No\.\s+)?\d+[-–]\d+"),
    re.compile(r"\b(?:[A-Z][a-z]*\.?\s+){1,4}(?:Code|Stat\.?|Statutes|Act)\s*§+\s*\d+[\w.\-()]*"),
    re.compile(r"§§?\s*\d+[\w.\-()]*"),
]


class AuditDecision(BaseModel):
    passed: bool = Field(
        description="True ONLY if all factual claims in the draft are strictly backed by the SOURCES."
    )
    correction_instructions: str = Field(
        description="Exact fixes or deletions required if passed is False. Empty string if True."
    )
    supporting_urls: list[str] = Field(
        description=(
            "Exact SOURCE URLs (as given in the SOURCES block) whose content directly supports "
            "the DRAFT's claims. Empty list if none."
        )
    )


def is_primary_source(url: str) -> bool:
    """True for any .gov host or law.cornell.edu (including subdomains)."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host.endswith(".gov") or host == "law.cornell.edu" or host.endswith(".law.cornell.edu")


def extract_statutory_citations(text: str) -> list:
    """Pulls statutory/regulatory citations out of source text, de-duplicated in order."""
    found = []
    for pattern in STATUTE_PATTERNS:
        for match in pattern.finditer(text or ""):
            citation = " ".join(match.group(0).split()).rstrip(".,;:")
            if citation and not any(citation in existing for existing in found):
                found.append(citation)
    return found


def search_live_evidence(query: str) -> tuple:
    """Fetches grounded snippets from the live web, official sources first.

    1. Searches only PRIMARY_DOMAINS.
    2. Only if that returns fewer than MIN_PRIMARY_RESULTS, runs an unrestricted
       fallback search and appends its results (de-duplicated by URL) after the
       primary ones.

    Returns (evidence_text, sources) where sources is a list of
    {"title", "url", "citations", "primary"} dicts taken directly from Tavily results.
    """
    primary = tavily.search(
        query=query[:400],
        search_depth="advanced",
        include_domains=PRIMARY_DOMAINS,
        max_results=MAX_RESULTS,
    )
    raw_results = list(primary.get("results", []))

    if len(raw_results) < MIN_PRIMARY_RESULTS:
        fallback = tavily.search(query=query[:400], search_depth="advanced", max_results=MAX_RESULTS)
        seen = {r.get("url") for r in raw_results}
        for r in fallback.get("results", []):
            if r.get("url") not in seen:
                raw_results.append(r)
                seen.add(r.get("url"))
    snippets = [
        f"SOURCE ({r['url']}):\n{r['content']}"
        for r in raw_results
    ]
    sources = [
        {
            "title": (r.get("title") or "").strip() or "Untitled source",
            "url": r.get("url", ""),
            "citations": extract_statutory_citations(
                f"{r.get('title') or ''}\n{r.get('content') or ''}"
            ),
            "primary": is_primary_source(r.get("url", "")),
        }
        for r in raw_results
    ]
    return "\n\n---\n\n".join(snippets), sources


def draft_with_gemini(messages: list) -> str:
    """Calls Gemini 4 Hydrogen with automatic retries and fallback to Gemini 3.8 Flash on 503 spikes."""
    return completion(
        model="gemini/gemini-4-hydrogen",
        fallbacks=["gemini/gemini-3.8-flash"],
        num_retries=2,
        messages=messages,
    ).choices[0].message.content


def generate_verified_response(user_request: str, max_retries: int = 2) -> dict:
    """Runs the Tavily -> Gemini draft -> Claude audit loop.

    Returns {"answer", "status", "sources"}. When the Claude audit passes, status
    is VERIFIED (PRIMARY SOURCE) if at least one supporting source is .gov or
    law.cornell.edu, otherwise VERIFIED (SECONDARY SOURCES ONLY). It is
    NEEDS REVIEW when sources are missing or the audit never passed
    (unsupported or conflicting claims).
    """
    evidence, sources = search_live_evidence(user_request)

    if not evidence.strip():
        return {
            "answer": "No reliable external sources were found to verify this request.",
            "status": STATUS_NEEDS_REVIEW,
            "sources": sources,
        }

    draft_messages = [
        {
            "role": "system",
            "content": (
                "Answer or verify the user's request clearly and directly using ONLY the provided SOURCES. "
                "Do not add outside facts from memory. Do not output annotations, tags, or brackets—write "
                "clean, natural prose. Be strictly deterministic and factual."
            ),
        },
        {
            "role": "user",
            "content": f"SOURCES:\n{evidence}\n\nUSER REQUEST:\n{user_request}",
        },
    ]

    draft = draft_with_gemini(draft_messages)

    for _ in range(max_retries):
        audit_raw = completion(
            model="anthropic/claude-sonnet-5-5",
            num_retries=2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict silent fact-checker. Compare the DRAFT against the SOURCES. "
                        "Set passed=True ONLY if every factual claim in the DRAFT is directly supported "
                        "by the SOURCES. If any detail is unsupported, exaggerated, or contradicted, set "
                        "passed=False and specify what must be fixed or removed. In supporting_urls, list "
                        "the exact SOURCE URLs whose content directly supports the DRAFT's claims."
                    ),
                },
                {
                    "role": "user",
                    "content": f"SOURCES:\n{evidence}\n\nDRAFT:\n{draft}",
                },
            ],
            response_format=AuditDecision,
        ).choices[0].message.content

        decision = json.loads(audit_raw)
        if decision["passed"]:
            return {
                "answer": draft,
                "status": verified_status(decision.get("supporting_urls") or [], sources),
                "sources": sources,
            }

        draft_messages.append({"role": "assistant", "content": draft})
        draft_messages.append(
            {
                "role": "user",
                "content": (
                    "Your draft failed verification. Fix these issues using ONLY the SOURCES above, "
                    "or remove any claim that cannot be proven:\n"
                    f"{decision['correction_instructions']}\n\n"
                    "Return ONLY the clean, final rewritten answer with no meta-commentary."
                ),
            }
        )

        draft = draft_with_gemini(draft_messages)

    # The final rewrite was never confirmed by the audit.
    return {"answer": draft, "status": STATUS_NEEDS_REVIEW, "sources": sources}


def verified_status(supporting_urls: list, sources: list) -> str:
    """Picks the VERIFIED label from the sources the audit said support the answer.

    Only URLs that were actually in the evidence count. If the audit named none
    that match, all evidence sources are used, since the audit passed against them.
    """
    known = {s["url"] for s in sources}
    supporting = [u for u in supporting_urls if u in known] or list(known)
    if any(is_primary_source(u) for u in supporting):
        return STATUS_VERIFIED_PRIMARY
    return STATUS_VERIFIED_SECONDARY


def format_sources(sources: list) -> str:
    if not sources:
        return "- None returned by Tavily."
    lines = []
    for s in sources:
        tag = "Official" if s.get("primary") else "Secondary"
        line = f"- [{s['title']}]({s['url']}) — {s['url']} ({tag})"
        if s["citations"]:
            line += f"\n  - Statutory citations: {'; '.join(s['citations'])}"
        lines.append(line)
    return "\n".join(lines)


def build_markdown(query: str, result: dict) -> str:
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    header = "\n".join(
        [
            f"1. **Verification Status:** {result['status']}",
            f"2. **Audited Query:** {query}",
            f"3. **Timestamp (UTC):** {timestamp}",
            "4. **Primary Sources & URLs:**",
        ]
    )
    return f"{header}\n\n{format_sources(result['sources'])}\n\n---\n\n{result['answer'].strip()}\n"


if __name__ == "__main__":
    request_text = INBOX_FILE.read_text(encoding="utf-8").strip()
    if not request_text:
        raise ValueError("inbox/request.txt is empty.")

    result = generate_verified_response(request_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(build_markdown(request_text, result), encoding="utf-8")
    print(f"Verification complete ({result['status']}). Saved output to verified-answers/latest.md")
