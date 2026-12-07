"""Build exact-token retrieval probes and score raw completion responses."""

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter
from urllib.request import Request, urlopen

from tokenizers import Tokenizer


TARGETS = ((0.1, "cedar"), (0.5, "birch"), (0.9, "maple"))
CODES = ("violet", "silver", "amber", "orange", "green", "yellow")
NEW_TOKENS = 32


def build_probe(tokenizer, model, context, seed, new_tokens=NEW_TOKENS):
    if context < 1024:
        raise ValueError("The probe needs at least 1,024 context tokens")
    target = context - new_tokens
    if new_tokens < 1 or target < 512:
        raise ValueError("Reserve at least one completion token and 512 prompt tokens")
    rng = random.Random(seed)
    codes = rng.sample(CODES, k=len(TARGETS))
    prefix = (
        "<|im_start|>user\nRead the forwarding log and look up the access codes "
        "for the cedar, birch and maple lockers. The question is repeated after the log.\n"
        "BEGIN LOG\n"
    )
    suffix = (
        "\nEND LOG\nWhat are the access codes for the cedar, birch and maple lockers, "
        "in that order? Give only the three code words, separated by commas."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    records = []
    for i in range(target // 10 + 1):
        depot = rng.choice(("north", "south", "west", "river", "hill", "central"))
        item = rng.choice(("envelopes", "crates", "samples", "labels", "manifests"))
        records.append(f"Entry {i:05d}. The {depot} depot forwarded {rng.randrange(1, 96)} {item}.\n")
    filler = "".join(records)
    encoding = tokenizer.encode(filler, add_special_tokens=False)
    ends = [end for _, end in encoding.offsets]

    def filler_boundary(token_count):
        return filler.index("\n", ends[token_count]) + 1

    # Place the records at line boundaries. Measure their true token positions
    # again after tokenizing the complete prompt with its template.
    pieces = [prefix]
    start = 0
    inserted = len(tokenizer.encode(prefix, add_special_tokens=False).ids)
    for (fraction, locker), code in zip(TARGETS, codes):
        end = filler_boundary(int(target * fraction) - inserted)
        record = f"The access code for the {locker} locker is {code}.\n"
        pieces.extend((filler[start:end], record))
        inserted += len(tokenizer.encode(record, add_special_tokens=False).ids)
        start = end
    pieces.append(filler[start:filler_boundary(target - inserted - 80)])
    log = "".join(pieces)
    padding = target - len(tokenizer.encode(log + suffix, add_special_tokens=False).ids)
    for _ in range(8):
        prompt = log + " status" * padding + suffix
        encoding = tokenizer.encode(prompt, add_special_tokens=False)
        correction = target - len(encoding.ids)
        if correction == 0:
            break
        padding += correction
    else:
        raise ValueError("Could not produce the requested prompt length")

    ends = [end for _, end in encoding.offsets]
    # Special tokens and ordinary English records are all ASCII in this probe.
    depths = []
    for (fraction, locker), code in zip(TARGETS, codes):
        char = prompt.index(f"The access code for the {locker} locker is {code}.")
        position = bisect_left(ends, char + 1)
        if abs(position / target - fraction) > 0.04:
            raise ValueError(f"{locker} record landed at token {position} of {target}")
        depths.append({"locker": locker, "code": code, "token": position})

    request = {"model": model, "prompt": prompt, "max_tokens": new_tokens, "temperature": 0}
    if len(json.dumps(request, separators=(",", ":"))) >= 1024 * 1024:
        # The long probe fits Phlegm's HTTP body budget as a token ID array.
        request["prompt"] = encoding.ids
    return request, {"context": context, "prompt_tokens": target, "seed": seed, "records": depths}, encoding.ids


def score_probe(metadata, text, actual_tokens):
    expected = [record["code"] for record in metadata["records"]]
    words = re.findall(r"[a-z]+", text.lower())
    observed = [word for word in words if word in CODES]
    recalled = observed == expected
    return {
        "text": text,
        "expected_prompt_tokens": metadata["prompt_tokens"],
        "actual_prompt_tokens": actual_tokens,
        "observed_codes": observed,
        "recalled": {word: word in observed for word in expected},
        "exact_answer": words == expected,
        "passed": recalled and actual_tokens == metadata["prompt_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    parser.add_argument("--out", type=Path, required=True)
    server = parser.add_mutually_exclusive_group()
    server.add_argument("--base", help="send the probe to a running Phlegm server")
    server.add_argument("--llama-base", help="send the same token IDs to a running llama.cpp server")
    parser.add_argument("--timeout", type=int, default=5500)
    args = parser.parse_args()
    request, metadata, token_ids = build_probe(
        Tokenizer.from_file(str(args.tokenizer)), args.model, args.context, args.seed, args.new_tokens,
    )
    if args.base or args.llama_base:
        if args.llama_base:
            url = args.llama_base.rstrip("/") + "/completion"
            request = {"prompt": token_ids, "n_predict": args.new_tokens, "temperature": 0,
                       "cache_prompt": False, "return_tokens": True}
        else:
            url = args.base.rstrip("/") + "/v1/completions"
        payload = json.dumps(request, separators=(",", ":")).encode()
        req = Request(url, data=payload, headers={"Content-Type": "application/json"})
        started = perf_counter()
        with urlopen(req, timeout=args.timeout) as reply:
            response = json.load(reply)
        if args.llama_base:
            score = score_probe(metadata, response["content"], response["tokens_evaluated"])
        else:
            score = score_probe(metadata, response["choices"][0]["text"], response["usage"]["prompt_tokens"])
        result = {"metadata": metadata, "request_sha256": sha256(payload).hexdigest(),
                  "prompt_ids_sha256": sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest(),
                  "elapsed_s": perf_counter() - started, "response": response, "score": score}
    else:
        result = {"metadata": metadata, "request": request}
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    if args.base or args.llama_base:
        print(json.dumps(score), flush=True)
        return 0 if score["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
