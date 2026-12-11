import os
import re
import gzip
import html
import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from http.client import HTTPException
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
STATUS_PRIMARY_LOOKUP_FAILED = "NOT VERIFIED – PRIMARY LOOKUP FAILED"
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
# One retry with a longer timeout: first attempt 30s, second 90s.
HTTP_TIMEOUTS = (30, 90)
# HTTP 429: wait for Retry-After before the retry, or this default if the header is
# missing or unreadable. Waits are capped so a run can't stall for long.
DEFAULT_RETRY_AFTER = 10
MAX_RETRY_AFTER = 60
MAX_ECFR_CHARS = 20000
MAX_FR_DOCS_PER_PART = 3
CFR_QUERY_PATTERN = re.compile(
    r"\b(\d{1,2})\s*C\.?\s?F\.?\s?R\.?\s*(?:§+|[Pp]art|[Pp]t\.)?\s*(\d+[a-z]?)(?:\.(\d+[a-z]?))?"
)

# Common statutory / regulatory citation shapes found in source snippets, e.g.
# "29 U.S.C. § 207", "29 C.F.R. 541.100", "Cal. Lab. Code § 226.7", "Section 12(b)", "Pub. L. 117-328".
_SUBSECTIONS = r"(?:\([0-9A-Za-z]+\))*"
STATUTE_PATTERNS = [
    re.compile(r"\b\d+\s+U\.?\s?S\.?\s?C\.?(?:A\.?)?\s*§*\s*\d+[a-z]*(?:-\d+)?" + _SUBSECTIONS),
    re.compile(r"\b\d+\s+C\.?\s?F\.?\s?R\.?\s*(?:§+|Part|pt\.)?\s*\d+[a-z]?(?:\.\d+[a-z]?)?" + _SUBSECTIONS),
    re.compile(r"\bPub(?:lic)?\.?\s+L(?:aw)?\.?\s+(?:No\.\s+)?\d+[-–]\d+"),
    re.compile(r"\b(?:[A-Z][a-z]*\.?\s+){1,4}(?:Code|Stat\.?|Statutes|Act)\s*§+\s*\d+[a-z]?(?:\.\d+[a-z]?)*" + _SUBSECTIONS),
    re.compile(r"§§?\s*\d+[a-z]?(?:\.\d+[a-z]?)?" + _SUBSECTIONS),
]

# Lines printed by the primary (eCFR / Federal Register) lookups. They go to the
# Action log and are also written to the end of verified-answers/latest.md.
LOOKUP_LOG = []


def log_lookup(message: str) -> None:
    line = f"[primary-lookup] {message}"
    LOOKUP_LOG.append(line)
    print(line, flush=True)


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


def is_cornell_lii(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host == "law.cornell.edu" or host.endswith(".law.cornell.edu")


def is_primary_source(url: str) -> bool:
    """True only for .gov hosts. Cornell LII is a reliable secondary copy, not primary."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    return host.endswith(".gov")


def extract_statutory_citations(text: str) -> list:
    """Pulls statutory/regulatory citations out of source text, de-duplicated in order."""
    found = []
    for pattern in STATUTE_PATTERNS:
        for match in pattern.finditer(text or ""):
            citation = " ".join(match.group(0).split()).rstrip(".,;:")
            if citation and not any(citation in existing for existing in found):
                found.append(citation)
    return found


# Bare section citations in a question, e.g. "1324a(e)(5)" or "274a.10" with no
# "8 U.S.C." / "8 CFR" in front. Needs a letter suffix or a subsection so plain
# numbers, dollar amounts and dates are not picked up.
BARE_CITATION_PATTERN = re.compile(
    r"(?<![\w.§$,])(\d+[a-z]+(?:\.\d+[a-z]?)?" + _SUBSECTIONS + r"|\d+(?:\.\d+)?(?:\([0-9A-Za-z]+\))+)(?![\w])"
)


def normalize_citation(citation: str) -> str:
    """'8 U.S.C. § 1324a(e)(5)' -> '8usc1324a(e)(5)'; '28 C.F.R. 85.5' -> '28cfr85.5'."""
    c = re.sub(r"U\.?\s?S\.?\s?C\.?(?:A\.?)?", "usc", citation)
    c = re.sub(r"C\.?\s?F\.?\s?R\.?", "cfr", c)
    return re.sub(r"[\s§]", "", c).lower().rstrip(".")


def _same_or_subsection(c: str, q: str) -> bool:
    return c == q or (c.startswith(q) and c[len(q)] == "(")


def citation_matches(citation: str, query_cites: list, bare_cites: list = ()) -> bool:
    """True if the citation is one the query names, or a subsection of one.

    Full query citations ("8usc1324a(e)(5)") must match title and code; bare ones
    ("1324a(e)(5)") match the section part of any U.S.C. or CFR citation.
    """
    c = normalize_citation(citation)
    if any(_same_or_subsection(c, q) for q in query_cites):
        return True
    section = re.sub(r"^\d+(usc|cfr)", "", c)
    return section != c and any(_same_or_subsection(section, b) for b in bare_cites)


def query_citations(query: str) -> tuple:
    """(full, bare) normalized citations named in the query."""
    full = [normalize_citation(c) for c in extract_statutory_citations(query)]
    full = [q for q in full if re.match(r"\d+(usc|cfr)", q)]
    bare = []
    for m in BARE_CITATION_PATTERN.finditer(query):
        b = m.group(1).lower()
        if b not in bare:
            bare.append(b)
    return full, bare


def relevant_citations(citations: list, query: str) -> list:
    """Keeps only citations the query names (and their subsections), with or
    without "8 U.S.C." / "8 CFR" in front. A query that names none keeps the full list.
    """
    full, bare = query_citations(query)
    if not full and not bare:
        return citations
    return [c for c in citations if citation_matches(c, full, bare)]


def describe_error(exc: Exception) -> str:
    """'HTTP 503 Service Unavailable' for HTTP errors, otherwise the exception repr."""
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code} {exc.reason}"
    return repr(exc)


def is_retryable(exc: Exception) -> bool:
    """Timeouts, connection problems, HTTP 429 and HTTP 5xx are retried; other HTTP 4xx is not."""
    if isinstance(exc, HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, (TimeoutError, URLError, ConnectionError, HTTPException))


def retry_wait(exc: Exception) -> tuple:
    """Seconds to wait before retrying, and a note on where that number came from.

    Honors Retry-After (seconds or an HTTP date) when present; HTTP 429 without a
    usable header waits DEFAULT_RETRY_AFTER. Other errors retry immediately.
    """
    if not isinstance(exc, HTTPError):
        return 0, ""
    header = exc.headers.get("Retry-After") if exc.headers else None
    wait = None
    if header:
        header = header.strip()
        if header.isdigit():
            wait = int(header)
        else:
            try:
                wait = max(0, int((parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()))
            except (TypeError, ValueError):
                wait = None
    if wait is None:
        if exc.code != 429:
            return 0, ""
        wait, source = DEFAULT_RETRY_AFTER, "no usable Retry-After header, default wait"
    else:
        source = f"Retry-After: {header}"
    if wait > MAX_RETRY_AFTER:
        return MAX_RETRY_AFTER, f"{source}, capped at {MAX_RETRY_AFTER}s"
    return wait, source


def http_get(url: str, params: dict = None) -> bytes:
    """GET with gzip support (eCFR refuses uncompressed responses).

    Tries once per entry in HTTP_TIMEOUTS (30s, then a 90s retry). Timeouts,
    connection errors, HTTP 429 and HTTP 5xx (e.g. 503) are retried; other HTTP 4xx
    is not. Before a retry it waits for Retry-After when the server sends one (429
    without it waits DEFAULT_RETRY_AFTER). Every failed attempt is logged with its
    status code or error, and any wait.
    """
    if params:
        url = f"{url}?{urlencode(params, doseq=True)}"
    req = Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "truth-checker-agent"})
    for attempt, timeout in enumerate(HTTP_TIMEOUTS, start=1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body
        except Exception as exc:
            retry = is_retryable(exc) and attempt < len(HTTP_TIMEOUTS)
            wait, wait_source = retry_wait(exc) if retry else (0, "")
            if retry:
                outcome = f"retrying after {wait}s ({wait_source})" if wait else "retrying"
            elif not is_retryable(exc):
                outcome = "not retryable"
            else:
                outcome = "no retries left"
            log_lookup(
                f"attempt {attempt}/{len(HTTP_TIMEOUTS)} ({timeout}s timeout) failed for {url}: "
                f"{describe_error(exc)}; {outcome}"
            )
            if not retry:
                raise
            if wait:
                time.sleep(wait)


def cfr_citations_in_query(query: str) -> list:
    """Returns unique (title, part, section_or_None) tuples cited in the query, e.g. 28 CFR 85.5."""
    found = []
    for title, part, sub in CFR_QUERY_PATTERN.findall(query):
        cite = (title, part, f"{part}.{sub}" if sub else None)
        if cite not in found:
            found.append(cite)
    return found


def fetch_ecfr_section(title: str, section: str) -> dict:
    """Current text of one CFR section from the official eCFR API.

    Uses the title's live "up to date as of" date (the same date the eCFR page
    shows), fetched fresh on every run, plus the section's own last amendment date.
    """
    titles = json.loads(http_get(f"{ECFR_API}/titles.json"))["titles"]
    meta = next(t for t in titles if str(t["number"]) == title)
    as_of = meta["up_to_date_as_of"]
    part = section.split(".")[0]
    xml = http_get(
        f"{ECFR_API}/full/{as_of}/title-{title}.xml",
        {"part": part, "section": section},
    ).decode("utf-8", errors="replace")
    text = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml))).strip()
    if len(text) > MAX_ECFR_CHARS:
        text = text[:MAX_ECFR_CHARS] + " [truncated]"

    amended = None
    try:
        versions = json.loads(
            http_get(f"{ECFR_API}/versions/title-{title}.json", {"section": section})
        )["content_versions"]
        amended = max(v["amendment_date"] for v in versions) if versions else None
    except Exception as exc:
        log_lookup(f"could not read amendment date for {title} CFR {section}: {describe_error(exc)}")

    dated = f"up to date as of {as_of}" + (f"; section last amended {amended}" if amended else "")
    return {
        "title": f"eCFR {title} CFR {section} ({dated})",
        "url": f"https://www.ecfr.gov/current/title-{title}/section-{section}",
        "content": f"Current official text of {title} CFR {section} from eCFR ({dated}):\n{text}",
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


def fetch_official_regulations(query: str) -> tuple:
    """Current eCFR text and newest Federal Register rules for CFR citations in the query.

    Returns (results, failed) where failed lists {"title", "section", "error"} for every
    cited section whose eCFR fetch failed after all retries. Failures never stop the run.
    """
    results, failed = [], []
    for title, part, section in cfr_citations_in_query(query):
        if section:
            try:
                doc = fetch_ecfr_section(title, section)
                results.append(doc)
                log_lookup(f"OK {doc['title']}")
            except Exception as exc:
                failed.append({"title": title, "section": section, "error": describe_error(exc)})
                log_lookup(f"PRIMARY LOOKUP FAILED: eCFR {title} CFR {section}: {describe_error(exc)}")
        if not part.isdigit():
            # The Federal Register API only accepts numeric parts (e.g. rejects 8 CFR 274a);
            # dropping the letter would query a different part.
            log_lookup(f"skipped Federal Register lookup for {title} CFR part {part} (API needs a numeric part)")
            continue
        try:
            rules = fetch_federal_register_rules(title, part)
            results.extend(rules)
            log_lookup(f"OK Federal Register {title} CFR part {part}: {len(rules)} final rule(s)")
        except Exception as exc:
            log_lookup(f"Federal Register lookup failed for {title} CFR part {part}: {describe_error(exc)}")
    return results, failed


def copy_of_failed_section(url: str, failed: list) -> str:
    """If a search result is a copy of a section whose eCFR fetch failed,
    returns that citation (e.g. '8 CFR 274a.10'), else ''."""
    path = urlparse(url).path.lower()
    for f in failed:
        sec = re.escape(f["section"].lower())
        if re.search(rf"(?:section-|/){sec}(?:$|[/?#])", path):
            return f"{f['title']} CFR {f['section']}"
    return ""


def search_live_evidence(query: str) -> tuple:
    """Fetches grounded snippets, official sources first.

    0. For CFR citations in the query, adds the current eCFR section text and the
       newest Federal Register final rules for that part.
    1. Searches only PRIMARY_DOMAINS with Tavily.
    2. Only if that Tavily search returns fewer than MIN_PRIMARY_RESULTS, runs an
       unrestricted fallback search.
    All results are de-duplicated by URL, in that order.

    Returns (evidence_text, sources, failed_lookups) where sources is a list of
    {"title", "url", "citations", "primary", "copy_of_failed"} dicts. A search-result copy
    of a section whose eCFR fetch failed is never counted as primary.
    """
    primary = tavily.search(
        query=query[:400],
        search_depth="advanced",
        include_domains=PRIMARY_DOMAINS,
        max_results=MAX_RESULTS,
    )
    primary_results = primary.get("results", [])

    official, failed = fetch_official_regulations(query)
    candidates = official + list(primary_results)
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
    sources = []
    for r in raw_results:
        url = r.get("url", "")
        copy_of = copy_of_failed_section(url, failed)
        if copy_of:
            log_lookup(f"not counting {url} as primary: copy of {copy_of}, whose eCFR fetch failed")
        sources.append(
            {
                "title": (r.get("title") or "").strip() or "Untitled source",
                "url": url,
                "citations": relevant_citations(
                    extract_statutory_citations(f"{r.get('title') or ''}\n{r.get('content') or ''}"),
                    query,
                ),
                "primary": is_primary_source(url) and not copy_of,
                "copy_of_failed": copy_of,
            }
        )
    return "\n\n---\n\n".join(snippets), sources, failed


def draft_with_gemini(messages: list) -> str:
    """Calls Gemini 4 Hydrogen with automatic retries and fallback to Gemini 3.8 Flash on 503 spikes."""
    return completion(
        model="gemini/gemini-4-hydrogen",
        fallbacks=["gemini/gemini-3.8-flash"],
        num_retries=2,
        messages=messages,
    ).choices[0].message.content


def generate_verified_response(user_request: str, max_retries: int = 2) -> dict:
    """Runs the verification loop and applies the primary-lookup rule.

    If any cited section's eCFR fetch failed, the status starts with
    NOT VERIFIED – PRIMARY LOOKUP FAILED: an answer is never labelled VERIFIED when
    a primary fetch failed. If the answer would also be NEEDS REVIEW, both are
    shown ("NOT VERIFIED – PRIMARY LOOKUP FAILED | NEEDS REVIEW").
    """
    result = run_verification_loop(user_request, max_retries)
    if result.get("failed_lookups"):
        if result["status"] == STATUS_NEEDS_REVIEW:
            result["status"] = f"{STATUS_PRIMARY_LOOKUP_FAILED} | {STATUS_NEEDS_REVIEW}"
        else:
            result["status"] = STATUS_PRIMARY_LOOKUP_FAILED
    return result


def run_verification_loop(user_request: str, max_retries: int = 2) -> dict:
    """Runs the Tavily -> Gemini draft -> Claude audit loop.

    Returns {"answer", "status", "review_reason", "sources", "failed_lookups"}. When the
    Claude audit passes AND the draft actually answers the request, status is
    VERIFIED (PRIMARY SOURCE) if at least one supporting source is .gov
    (Cornell LII counts as secondary), otherwise VERIFIED (SECONDARY SOURCES ONLY). It is
    NEEDS REVIEW when sources are missing, the audit never passed
    (unsupported or conflicting claims), or the draft is accurate but does not
    resolve the request. generate_verified_response overrides all of these when a
    primary lookup failed.
    """
    evidence, sources, failed = search_live_evidence(user_request)

    if not evidence.strip():
        return {
            "answer": "No reliable external sources were found to verify this request.",
            "status": STATUS_NEEDS_REVIEW,
            "review_reason": "No sources were found.",
            "sources": sources,
            "failed_lookups": failed,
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
                    "failed_lookups": failed,
                }
            return {
                "answer": draft,
                "status": verified_status(decision.get("supporting_urls") or [], sources),
                "review_reason": "",
                "sources": sources,
                "failed_lookups": failed,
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
        "failed_lookups": failed,
    }


def verified_status(supporting_urls: list, sources: list) -> str:
    """Picks the VERIFIED label from the sources the audit said support the answer.

    Only URLs that were actually in the evidence count. If the audit named none
    that match, all evidence sources are used, since the audit passed against them.
    """
    primary_by_url = {s["url"]: s["primary"] for s in sources}
    supporting = [u for u in supporting_urls if u in primary_by_url] or list(primary_by_url)
    if any(primary_by_url[u] for u in supporting):
        return STATUS_VERIFIED_PRIMARY
    return STATUS_VERIFIED_SECONDARY


def format_sources(sources: list) -> str:
    if not sources:
        return "- None found."
    lines = []
    for s in sources:
        if s.get("copy_of_failed"):
            tag = f"Copy found by search; primary lookup of {s['copy_of_failed']} failed"
        elif is_cornell_lii(s["url"]):
            tag = "Reliable secondary copy"
        else:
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
    for f in result.get("failed_lookups") or []:
        body += (f"**Primary lookup failed:** {f['title']} CFR {f['section']} could not be fetched "
                 f"from eCFR ({f['error']}). Any copy of it above came from search results.\n\n")
    if result.get("review_reason"):
        body += f"**Review Reason:** {result['review_reason']}\n\n"
    body += f"---\n\n{result['answer'].strip()}\n"
    if LOOKUP_LOG:
        body += "\n---\n\n**Primary lookup log:**\n\n```\n" + "\n".join(LOOKUP_LOG) + "\n```\n"
    return body


if __name__ == "__main__":
    request_text = INBOX_FILE.read_text(encoding="utf-8").strip()
    if not request_text:
        raise ValueError("inbox/request.txt is empty.")

    result = generate_verified_response(request_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(build_markdown(request_text, result), encoding="utf-8")
    print(f"Verification complete ({result['status']}). Saved output to verified-answers/latest.md")
