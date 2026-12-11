import os
import re
import gzip
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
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

# Official regulation lookups for CFR citations named in the query.
ECFR_API = "https://www.ecfr.gov/api/versioner/v1"
FEDERAL_REGISTER_API = "https://www.federalregister.gov/api/v1/documents.json"
HTTP_TIMEOUT = 30
HTTP_ATTEMPTS = 2
MAX_ECFR_CHARS = 20000
MAX_FR_DOCS_PER_PART = 3
CFR_QUERY_PATTERN = re.compile(
    r"\b(\d{1,2})\s*C\.?\s?F\.?\s?R\.?\s*(?:§+|[Pp]art|[Pp]t\.)?\s*(\d+[a-z]?)(?:\.(\d+[a-z]?))?"
)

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
    answers_query: bool = Field(
        description=(
            "True ONLY if the DRAFT actually gives the specific answer the USER REQUEST asks for. "
            "False if it says the answer cannot be determined from the sources, gives only partial "
            "or historical information instead, or otherwise leaves the question unresolved."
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


def http_get(url: str, params: dict = None) -> bytes:
    """GET with gzip support (eCFR refuses uncompressed responses) and one retry."""
    if params:
        url = f"{url}?{urlencode(params, doseq=True)}"
    req = Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "truth-checker-agent"})
    for attempt in range(HTTP_ATTEMPTS):
        try:
            with urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body
        except Exception:
            if attempt == HTTP_ATTEMPTS - 1:
                raise


def cfr_citations_in_query(query: str) -> list:
    """Returns unique (title, part, section_or_None) tuples cited in the query, e.g. 28 CFR 85.5."""
    found = []
    for title, part, sub in CFR_QUERY_PATTERN.findall(query):
        cite = (title, part, f"{part}.{sub}" if sub else None)
        if cite not in found:
            found.append(cite)
    return found


def fetch_ecfr_section(title: str, section: str) -> dict:
    """Current text of one CFR section from the official eCFR API."""
    titles = json.loads(http_get(f"{ECFR_API}/titles.json"))["titles"]
    issue_date = next(t["latest_issue_date"] for t in titles if str(t["number"]) == title)
    part = section.split(".")[0]
    xml = http_get(
        f"{ECFR_API}/full/{issue_date}/title-{title}.xml",
        {"part": part, "section": section},
    ).decode("utf-8", errors="replace")
    text = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml))).strip()
    if len(text) > MAX_ECFR_CHARS:
        text = text[:MAX_ECFR_CHARS] + " [truncated]"
    return {
        "title": f"eCFR (current as of {issue_date}): {title} CFR {section}",
        "url": f"https://www.ecfr.gov/current/title-{title}/section-{section}",
        "content": f"Current official text of {title} CFR {section}, eCFR issue date {issue_date}:\n{text}",
    }


def fetch_federal_register_rules(title: str, part: str) -> list:
    """Newest final rules in the Federal Register that affect a CFR part."""
    data = json.loads(
        http_get(
            FEDERAL_REGISTER_API,
            {
                "conditions[cfr][title]": title,
                "conditions[cfr][part]": part,
                "conditions[type][]": "RULE",
                "order": "newest",
                "per_page": MAX_FR_DOCS_PER_PART,
                "fields[]": ["title", "html_url", "publication_date", "abstract"],
            },
        )
    )
    return [
        {
            "title": f"Federal Register ({d['publication_date']}): {d['title']}",
            "url": d["html_url"],
            "content": (
                f"Final rule affecting {title} CFR part {part}, published {d['publication_date']}. "
                f"{d.get('abstract') or ''}"
            ),
        }
        for d in data.get("results", [])
    ]


def fetch_official_regulations(query: str) -> list:
    """Current eCFR text and newest Federal Register rules for CFR citations in the query.

    Failures are logged and skipped so the Tavily search still runs.
    """
    results = []
    for title, part, section in cfr_citations_in_query(query):
        if section:
            try:
                results.append(fetch_ecfr_section(title, section))
            except Exception as exc:
                print(f"eCFR lookup failed for {title} CFR {section}: {exc}")
        if not part.isdigit():
            # The Federal Register API only accepts numeric parts (e.g. rejects 8 CFR 274a);
            # dropping the letter would query a different part.
            print(f"Skipping Federal Register lookup for non-numeric part {title} CFR {part}.")
            continue
        try:
            results.extend(fetch_federal_register_rules(title, part))
        except Exception as exc:
            print(f"Federal Register lookup failed for {title} CFR part {part}: {exc}")
    return results


def search_live_evidence(query: str) -> tuple:
    """Fetches grounded snippets, official sources first.

    0. For CFR citations in the query, adds the current eCFR section text and the
       newest Federal Register final rules for that part.
    1. Searches only PRIMARY_DOMAINS with Tavily.
    2. Only if that Tavily search returns fewer than MIN_PRIMARY_RESULTS, runs an
       unrestricted fallback search.
    All results are de-duplicated by URL, in that order.

    Returns (evidence_text, sources) where sources is a list of
    {"title", "url", "citations", "primary"} dicts from the regulation lookups and Tavily results.
    """
    primary = tavily.search(
        query=query[:400],
        search_depth="advanced",
        include_domains=PRIMARY_DOMAINS,
        max_results=MAX_RESULTS,
    )
    primary_results = primary.get("results", [])

    candidates = fetch_official_regulations(query) + list(primary_results)
    if len(primary_results) < MIN_PRIMARY_RESULTS:
        fallback = tavily.search(query=query[:400], search_depth="advanced", max_results=MAX_RESULTS)
        candidates += fallback.get("results", [])

    raw_results, seen = [], set()
    for r in candidates:
        if r.get("url") and r["url"] not in seen:
            raw_results.append(r)
            seen.add(r["url"])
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

    Returns {"answer", "status", "review_reason", "sources"}. When the Claude audit
    passes AND the draft actually answers the request, status is
    VERIFIED (PRIMARY SOURCE) if at least one supporting source is .gov or
    law.cornell.edu, otherwise VERIFIED (SECONDARY SOURCES ONLY). It is
    NEEDS REVIEW when sources are missing, the audit never passed
    (unsupported or conflicting claims), or the draft is accurate but does not
    resolve the request.
    """
    evidence, sources = search_live_evidence(user_request)

    if not evidence.strip():
        return {
            "answer": "No reliable external sources were found to verify this request.",
            "status": STATUS_NEEDS_REVIEW,
            "review_reason": "No sources were found.",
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
                        "the exact SOURCE URLs whose content directly supports the DRAFT's claims. "
                        "Separately, set answers_query=True ONLY if the DRAFT gives the specific answer "
                        "the USER REQUEST asks for; set it False if the DRAFT says the answer cannot be "
                        "determined, or offers only partial or outdated information instead."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"USER REQUEST:\n{user_request}\n\nSOURCES:\n{evidence}\n\nDRAFT:\n{draft}"
                    ),
                },
            ],
            response_format=AuditDecision,
        ).choices[0].message.content

        decision = json.loads(audit_raw)
        if decision["passed"]:
            if not decision.get("answers_query", False):
                # Accurate, but the sources don't resolve the question; rewriting won't help.
                return {
                    "answer": draft,
                    "status": STATUS_NEEDS_REVIEW,
                    "review_reason": "The answer is supported by the sources but does not resolve the query.",
                    "sources": sources,
                }
            return {
                "answer": draft,
                "status": verified_status(decision.get("supporting_urls") or [], sources),
                "review_reason": "",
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
    return {
        "answer": draft,
        "status": STATUS_NEEDS_REVIEW,
        "review_reason": "The audit did not pass; claims may be unsupported or sources may conflict.",
        "sources": sources,
    }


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
        return "- None found."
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
    body = f"{header}\n\n{format_sources(result['sources'])}\n\n"
    if result.get("review_reason"):
        body += f"**Review Reason:** {result['review_reason']}\n\n"
    return f"{body}---\n\n{result['answer'].strip()}\n"


if __name__ == "__main__":
    request_text = INBOX_FILE.read_text(encoding="utf-8").strip()
    if not request_text:
        raise ValueError("inbox/request.txt is empty.")

    result = generate_verified_response(request_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(build_markdown(request_text, result), encoding="utf-8")
    print(f"Verification complete ({result['status']}). Saved output to verified-answers/latest.md")
