"""Group an open_qwen36 profile's per-layer timing by request and layer kind."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(source):
    with source.open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        header = next(rows, None)
        if not header or header.get("record") != "header" or header.get("version") != 1:
            raise ValueError(f"{source} is missing the version 1 profile header")
        requests = []
        for request in rows:
            if request.get("record") != "request":
                raise ValueError(f"Expected a request row in {source}")
            grouped = defaultdict(lambda: defaultdict(float))
            layers = set()
            for _ in range(request["layers"]):
                layer = next(rows, None)
                if (not layer or layer.get("record") != "layer" or layer["what"] != request["what"]
                        or layer["layer"] in layers):
                    raise ValueError(f"Incomplete layer rows for request {len(requests) + 1} in {source}")
                layers.add(layer["layer"])
                for name, value in layer.items():
                    if name.endswith("_ms"):
                        grouped[layer["kind"]][name] += value
            if layers != set(range(header["layers"])):
                raise ValueError(f"Unexpected layers for request {len(requests) + 1} in {source}")
            request["by_layer_kind"] = {
                kind: {name: round(value, 3) for name, value in timings.items()}
                for kind, timings in grouped.items()
            }
            requests.append(request)
        if not requests:
            raise ValueError(f"{source} contains no profiled requests")
    return {
        "engine": header,
        "requests": requests,
        "timing_notes": [
            "step includes sequential prefill and decode; classify by prompt length and position",
            "step host_ms includes NPU waits",
            "dispatch_ms sums overlapping host-observed intervals",
            "layer timing subfields can overlap",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.profile), indent=2) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
