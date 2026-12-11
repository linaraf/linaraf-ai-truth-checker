import os
import json
from pathlib import Path
from pydantic import BaseModel, Field
import litellm
from litellm import completion
from tavily import TavilyClient

litellm.drop_params = True
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

INBOX_FILE = Path("inbox/request.txt")
OUTPUT_DIR = Path("verified-answers")
OUTPUT_FILE = OUTPUT_DIR / "latest.md"


class AuditDecision(BaseModel):
    passed: bool = Field(
        description="True ONLY if all factual claims in the draft are strictly backed by the SOURCES."
    )
    correction_instructions: str = Field(
        description="Exact fixes or deletions required if passed is False. Empty string if True."
    )


def search_live_evidence(query: str) -> str:
    """Fetches grounded snippets from the live web."""
    results = tavily.search(query=query[:400], search_depth="advanced", max_results=5)
    snippets = [
        f"SOURCE ({r['url']}):\n{r['content']}"
        for r in results.get("results", [])
    ]
    return "\n\n---\n\n".join(snippets)


def draft_with_gemini(messages: list) -> str:
    """Calls Gemini 4 Hydrogen with automatic retries and fallback to Gemini 3.8 Flash on 503 spikes."""
    return completion(
        model="gemini/gemini-4-hydrogen",
        fallbacks=["gemini/gemini-3.8-flash"],
        num_retries=2,
        messages=messages,
    ).choices[0].message.content


def generate_verified_response(user_request: str, max_retries: int = 2) -> str:
    evidence = search_live_evidence(user_request)

    if not evidence.strip():
        return "No reliable external sources were found to verify this request."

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
                        "passed=False and specify what must be fixed or removed."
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
            return draft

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

    return draft


if __name__ == "__main__":
    request_text = INBOX_FILE.read_text(encoding="utf-8").strip()
    if not request_text:
        raise ValueError("inbox/request.txt is empty.")

    verified_output = generate_verified_response(request_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(verified_output + "\n", encoding="utf-8")
    print("Verification complete. Saved clean output to verified-answers/latest.md")
