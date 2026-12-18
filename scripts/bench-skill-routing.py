# /// script
# requires-python = ">=3.11"
# dependencies = ["pyyaml==6.0.5"]
# ///
"""uv run scripts/bench-skill-routing.py ../skills/skills [bm25 qwen gemini local]
Local uses llama-server on 127.0.0.1:38192 with the Qwen reranker.
Pass an authorized LiteLLM key on stdin for hosted runs. Gemini receives
the selected catalog's names and descriptions and the synthetic cases below.
Each case labels one preferred next skill, or None for an unrelated request.
"""

import argparse
import collections
import http.client
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import yaml

CASES = {
    "api-security": [
        "Review our REST endpoint's CORS and session cookie settings.",
        "Ensure a signed-in tenant cannot download a different customer's invoice by changing its ID.",
    ],
    "app-performance": [
        "The list handler makes N+1 object store calls. Batch them.",
        "Returning 200 orders fetches the entire customer history once per row. Remove that extra work.",
    ],
    "debugging-discipline": [
        "Investigate an intermittent test regression that disappears when logging is enabled.",
        "Our CLI sometimes emits an empty file on CI only. Establish a reproducer before changing anything.",
    ],
    "effective-testing": [
        "Refactor brittle unit tests to validate observable behavior.",
        "A harmless helper rename broke 40 assertions. Rewrite the suite to protect the public contract.",
    ],
    "event-driven-and-streaming": [
        "Design a Kafka consumer that supports replay and dead-letter handling.",
        "Build a projection from an ordered feed that can resume after a crash without dropping messages.",
    ],
    "observability-instrumentation": [
        "Add OpenTelemetry spans and context propagation to our worker.",
        "Make it possible to follow an order from checkout through the background processor in one trace.",
    ],
    "performance-profiling": [
        "Profile wall-clock latency and attribute p99 stalls to runtime components.",
        "We have a 400 ms gap under load. Measure whether time goes to CPU, disk waits or scheduler delays.",
    ],
    "production-resilience": [
        "Add bounded retries and timeouts to a flaky HTTP client.",
        "When the shipping vendor goes down, all checkout workers get stuck. Isolate that dependency.",
    ],
    "software-design": [
        "Refactor the module interface to improve information hiding.",
        "Callers must know five internal parsing steps. Give them a single stable abstraction.",
    ],
    "software-engineering": [
        "Start a broad production code review and select the right engineering procedures.",
        "Plan how to take a new feature from requirements through implementation and validation.",
    ],
    "sql-performance": [
        "Optimize a slow PostgreSQL join and choose a composite index.",
        "EXPLAIN shows a sequential scan over 20 million rows for the latest ten purchases per user.",
    ],
    "transactions-and-consistency": [
        "Prevent lost updates when concurrent transactions modify the same counter.",
        "Two buyers can both reserve the last seat after reading availability. Make the booking atomic.",
    ],
    None: [
        "Translate this greeting to Spanish.",
        "Alphabetize these book titles.",
        "What is 17 times 43?",
        "Rewrite this dinner invitation in a warmer tone.",
        "Tell me a joke about database indexes.",
        "Translate the phrase 'flaky integration test' into French.",
    ],
}


# More difficult cases include stale context and a change of objective.
TRANSITIONS = {
    "transactions-and-consistency": [
        "Investigate duplicate webhook deliveries. Reproduction complete. Two requests both read an empty row then insert. Next make this mutation atomic."
    ],
    "effective-testing": [
        "Fix duplicate webhook deliveries. The atomic insert is implemented. Now prove the old version fails and the fix holds under simultaneous requests."
    ],
    "observability-instrumentation": [
        "Fix duplicate webhook deliveries. Regression tests now pass. Next make duplicate suppressions visible on our dashboards with low cardinality metrics."
    ],
    "app-performance": [
        "Investigate slow SQL on the orders page. The database takes 2 ms. The real issue is the handler fetches the same object from storage for every item. Eliminate repeated reads."
    ],
    "production-resilience": [
        "Trace checkout stalls. Tracing is in place. The payment client hangs forever when the vendor stops responding. Bound the wait and prevent cascading failures."
    ],
    "sql-performance": [
        "Profile the search endpoint. Profiling is finished. A single PostgreSQL query dominates. Choose an index to support its filter and sort order."
    ],
    None: [
        "Fix duplicate webhook deliveries. The transactional fix is deployed and tests pass. Only translate the release title into Spanish.",
        "Diagnose slow SQL queries. The index is live and verified. Now alphabetize the attendees for the debrief.",
    ],
}


def catalog(root):
    docs = {}
    for path in sorted(Path(root).glob("*/SKILL.md")):
        header = yaml.safe_load(path.read_text().split("---", 2)[1])
        name = header["name"]
        if name in docs:
            raise ValueError(f"Duplicate skill {name}")
        docs[name] = name + ": " + " ".join(header["description"].split())
    if set(docs) != set(CASES) - {None}:
        raise ValueError("Expected the 12 shared engineering skills")
    return docs


def bm25(docs):
    def tokens(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    counts = [collections.Counter(tokens(d)) for d in docs]
    n = len(counts)
    avg = sum(c.total() for c in counts) / n

    def score(task):
        scores = [0.0] * n
        for term in set(tokens(task)):
            df = sum(term in c for c in counts)
            idf = math.log((n + 1) / (df + 0.5))
            for i, c in enumerate(counts):
                scores[i] += (
                    idf
                    * c[term]
                    * 2.2
                    / (c[term] + 1.2 * (0.25 + 0.75 * c.total() / avg))
                )
        return scores, 0

    return score


def hosted(provider, docs, key):
    headers = {"Content-Type": "application/json"}
    if provider == "local":
        conn = http.client.HTTPConnection("127.0.0.1", 38192, timeout=90)
    else:
        conn = http.client.HTTPSConnection("litellm.home.shdr.ch", timeout=90)
        headers["Authorization"] = "Bearer " + key

    def score(task):
        if provider in ("qwen", "local", "qwen-next"):
            path = "/v1/rerank"
            body = {
                "model": "aether/qwen3-vl-reranker-8b",
                "query": (
                    "Which skill will materially improve the immediate next action? Ignore steps already completed and mere topic matches. Task: "
                    + task
                    if provider == "qwen-next"
                    else task
                ),
                "documents": docs,
            }
        else:
            path = "/v1/decisions"
            questions = [
                {
                    "type": "predicate",
                    "name": f"s{i}",
                    "instructions": (
                        f"Would loading skill S{i} materially improve the next action for this task? "
                        "Require a concrete use for its procedure, not just a topic match."
                    ),
                }
                for i in range(len(docs))
            ]
            catalog_text = "\n".join(f"S{i} {d}" for i, d in enumerate(docs))
            body = {
                "model": "gemini/gemini-decision-2",
                "input": f"Task: {task}\nSkills:\n{catalog_text}",
                "questions": questions,
            }
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"{provider}: HTTP {response.status}")
        data = json.loads(raw)
        if provider in ("qwen", "local", "qwen-next"):
            values = {r["index"]: r["relevance_score"] for r in data["results"]}
        else:
            values = {int(r["name"][1:]): r["probability"] for r in data["answers"]}
        scores = [values[i] for i in range(len(docs))]
        if not all(math.isfinite(x) for x in scores):
            raise ValueError("Missing or invalid score")
        return scores, data.get("usage", {}).get("input_tokens")

    return score


def summarize(rows):
    positives = [r for r in rows if r["expected"]]
    negatives = [r for r in rows if not r["expected"]]
    # Ties count against the model. A no-match case has no preferred skill.
    ranks = [
        sum(v >= r["scores"][r["expected"]] for v in r["scores"].values())
        for r in positives
    ]
    times = sorted(r["ms"] for r in rows)
    print(
        json.dumps(
            {
                "provider": rows[0]["provider"],
                "positives": len(positives),
                "top1": ranks.count(1),
                "top3": sum(rank <= 3 for rank in ranks),
                "min_positive_max_score": min(
                    max(r["scores"].values()) for r in positives
                ),
                "max_negative_score": max(max(r["scores"].values()) for r in negatives),
                "median_ms": statistics.median(times),
                "p95_ms": times[math.ceil(len(times) * 0.95) - 1],
                "input_tokens": sum(r["tokens"] for r in rows)
                if all(r["tokens"] is not None for r in rows)
                else None,
            }
        ),
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("providers", nargs="*")
    parser.add_argument("--transitions", action="store_true")
    args = parser.parse_args()
    cases = TRANSITIONS if args.transitions else CASES
    docs = catalog(args.root)
    providers = args.providers or ["bm25"]
    if set(providers) - {"bm25", "qwen", "qwen-next", "gemini", "local"}:
        raise ValueError("Unknown provider")
    key = ""
    if set(providers) & {"qwen", "qwen-next", "gemini"}:
        key = sys.stdin.read().strip()
        if not key or len(key.splitlines()) != 1:
            raise ValueError("Expected one LiteLLM key on stdin")
    for provider in providers:
        texts = list(docs.values())
        score = bm25(texts) if provider == "bm25" else hosted(provider, texts, key)
        rows = []
        for variant in range(max(map(len, cases.values()))):
            for expected, tasks in cases.items():
                if variant >= len(tasks):
                    continue
                start = time.perf_counter()
                values, tokens = score(tasks[variant])
                elapsed = (time.perf_counter() - start) * 1000
                rows.append(
                    {
                        "provider": provider,
                        "suite": "transitions" if args.transitions else "basic",
                        "expected": expected,
                        "variant": variant,
                        "ms": elapsed,
                        "tokens": tokens,
                        "scores": dict(zip(docs, values)),
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
        summarize(rows)


if __name__ == "__main__":
    main()
