"""Run-specific sandbox client for the two-node full-parameter candidate.

This file replaces ``executor.py`` only in the new run's frozen source snapshot.
The existing stage-1 job continues to use its original local Docker executor.
"""
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def execute(payload, timeout=35):
    endpoint = os.environ.get("S1_SR_SANDBOX_URL")
    token_file = os.environ.get("S1_SR_SANDBOX_TOKEN_FILE")
    if not endpoint or not token_file:
        return {"valid": False, "error": "sandbox service is not configured"}
    try:
        token = Path(token_file).read_text().strip()
        if not token:
            raise ValueError("empty sandbox token")
        request = Request(
            endpoint.rstrip("/") + "/execute",
            data=json.dumps({"payload": payload, "timeout": timeout}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
            method="POST",
        )
        with urlopen(request, timeout=timeout + 90) as response:
            result = json.load(response)
        if not isinstance(result, dict) or not isinstance(result.get("valid"), bool):
            raise ValueError("invalid sandbox response")
        return result
    except (OSError, ValueError, HTTPError, URLError, TimeoutError) as exc:
        return {"valid": False, "error": "sandbox service: " + str(exc)[:700]}
