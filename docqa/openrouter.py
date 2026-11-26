"""Bits shared by every OpenRouter caller in docqa: the URL, the API key, and which failures to retry."""
import os

URL = "https://openrouter.ai/api/v1/chat/completions"


def api_key():
    """Key from the environment, else from ~/.hermes/.env or ~/me3/.env.  Never printed."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    for path in ("~/.hermes/.env", "~/me3/.env"):
        try:
            with open(os.path.expanduser(path), encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("export "):
                        line = line[7:]
                    if line.startswith("OPENROUTER_API_KEY="):
                        value = line.split("=", 1)[1].strip().strip("'\"")
                        if value:
                            return value
        except OSError:
            continue
    return None


def retryable(status, text):
    """Should a request that failed with this HTTP status and body be tried again?"""
    if status == 429 or status >= 500:
        return True
    # OpenRouter sometimes fails a request with 400 "cannot be relayed"; trying again works.
    return status == 400 and "cannot be relayed" in text
