from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(payload, key):
    values = payload.get(key)
    require(isinstance(values, list) and all(isinstance(x, dict) for x in values), f"invalid {key}")
    return values


def request_model(endpoint, model, source):
    data = json.dumps({"model": model, "temperature": 0, "max_tokens": 512,
                       "response_format": {"type": "json_schema", "json_schema": {"name": "lab_result", "schema": SCHEMA}},
                       "messages": [{"role":"system","content": PROMPT},
                                    {"role":"user","content":json.dumps(source, ensure_ascii=False)}]}).encode()
    req = urllib.request.Request(endpoint, data=data, headers={"Content-Type":"application/json"})
    # Don't let process proxy configuration reroute a local inference request.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=90) as handle:
        payload = json.loads(handle.read(1_000_001))
    try:
        choice = payload["choices"][0]
        require(choice.get("finish_reason") != "length", "model output was truncated")
        answer = json.loads(choice["message"]["content"])
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("server did not return a compatible chat response") from exc
    require(isinstance(answer, dict), "expected a JSON object")
    return answer


def main(argv=None):
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("source", type=Path, help="input JSON; sent only to the selected local model")
    parser.add_argument("--fixture", type=Path, help="read a canned model response instead of using a model")
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args(argv)
    try:
        source = json.loads(args.source.read_text(encoding="utf-8"))
        require(isinstance(source, dict), "expected a source JSON object")
        require(0 < args.port <= 65535, "invalid port")
        if args.fixture:
            response = json.loads(args.fixture.read_text(encoding="utf-8"))
        else:
            response = request_model(f"http://127.0.0.1:{args.port}/v1/chat/completions", args.model, source)
        require(isinstance(response, dict), "expected a response JSON object")
        output = validate(source, response)
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        return 2
    return 0

TITLE = 'LLM Rubric Feedback Coach'
SCHEMA = {'type': 'object', 'properties': {'criteria': {'type': 'array', 'items': {'type': 'object', 'properties': {'id': {'type': 'string'}, 'met': {'type': 'boolean'}, 'quote': {'type': 'string'}}, 'required': ['id', 'met', 'quote'], 'additionalProperties': False}}, 'next_step': {'type': 'string'}}, 'required': ['criteria', 'next_step'], 'additionalProperties': False}
PROMPT = 'Assess all criteria against the student answer. For each criterion copy its ID, mark met true or false, and if true copy an exact substring from the student answer verbatim with unchanged case and punctuation. An easy valid quote is the entire exact answer if it supports that criterion. For false use an empty quote. Return JSON with criteria and one concise next_step suggestion. Do not assign a grade.'

def validate(source, response):
    expected = {row["id"] for row in source["criteria"]}
    require(len(expected) == len(source["criteria"]), "duplicate rubric criteria")
    seen, feedback = set(), []
    for item in rows(response, "criteria"):
        ident, met, quote = item.get("id"), item.get("met"), item.get("quote")
        require(isinstance(ident, str) and ident in expected and ident not in seen, "unknown or duplicate criterion")
        require(type(met) is bool and isinstance(quote, str), "invalid criterion")
        require((bool(quote.strip()) and quote in source["answer"]) if met else quote == "", "invalid evidence quote")
        seen.add(ident)
        feedback.append({"id":ident,"met":met,"quote":quote})
    require(seen == expected, "missing criteria")
    step = response.get("next_step")
    require(isinstance(step, str) and 0 < len(step.strip()) <= 300, "invalid suggestion length")
    return {"criteria":feedback,"next_step":step.strip()}

if __name__ == "__main__":
    raise SystemExit(main())
