"""Validate and summarize the paired full versus DMA-only attention probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


MODELS = {"Qwen3-0.6B": "dx", "Qwen3.5-9B": "ax"}
CONTROL_BUNDLES = {"Qwen3-0.6B": "qwen3-0.6b-native-sliced-lookup-32768",
                   "Qwen3.5-9B": "qwen35-9b-native-bf16-mtp-262144"}
POSITIONS = (0, 32512)
DISPATCH = re.compile(
    r"^\s*the real walk\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+(\d+) calls/step",
    re.MULTILINE,
)
STEP = re.compile(r"^\s*submit-ahead, same ctx\s+[\d.]+\s+([\d.]+)", re.MULTILINE)
POWER_MODE = re.compile(r"^\s*Power Mode\s*:\s*(\S[^\r\n]*)", re.MULTILINE)


def read_log(path):
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return raw.decode(encoding), sha256(raw).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_arm(path, kernel):
    source, digest = read_log(path)
    dispatch = {}
    attention_ms = None
    for name, _, mean_ms, mib, calls in DISPATCH.findall(source):
        if name in dispatch:
            raise ValueError(f"Duplicate dispatch for {name} in {path}")
        dispatch[name] = (float(mib), int(calls))
        if name == kernel:
            attention_ms = float(mean_ms) * int(calls)
    step = STEP.findall(source)
    if not re.search(r"^DONE\s*$", source, re.MULTILINE) or len(step) != 1 or not attention_ms:
        raise ValueError(f"Incomplete decode timings in {path}")
    return {"sha256": digest, "dispatch": dispatch, "attention_ms": attention_ms, "step_ms": float(step[0])}


def paired(arms, field):
    control = [arms[i][field] for i in (0, 3)]
    null = [arms[i][field] for i in (1, 2)]
    return {"control_ms": control, "null_ms": null,
            "median_paired_saving_ms": median(a - b for a, b in zip(control, null))}


def verify_artifacts(image, control, probe, kernel):
    g = [read_json(bundle / "manifest.json")["gguf"] for bundle in (control, probe)]
    selected = [view["kernels"][kernel] for view in g]
    if selected[0] != selected[1]:
        raise ValueError(f"{kernel} descriptor changed between bundles")
    for side, bundle, view in zip(("control", "probe"), (control, probe), g):
        desc = view["kernels"][kernel]
        path = view["contexts"][desc["context"]]
        if path != image["image"] or sha256((bundle / path).read_bytes()).hexdigest() != image[side].lower():
            raise ValueError(f"{kernel} {side} image does not match its receipt")
        inst = sha256((bundle / desc["insts"]).read_bytes()).hexdigest()
        recorded = image.get(f"{side}_insts")
        if recorded and recorded.lower() != inst:
            raise ValueError(f"{kernel} {side} instruction stream does not match its receipt")
        image[f"{side}_insts"] = inst


def summarize(root, control_bundles=None):
    models = {}
    for model, kernel in MODELS.items():
        image_path = root / f"{model}.image.json"
        power_path = root / f"{model}.power.json"
        image = read_json(image_path)
        if control_bundles is not None:
            verify_artifacts(image, control_bundles / CONTROL_BUNDLES[model], root / f"{model}-probe-only", kernel)
        if (image["model"] != model or image["kernel"] != kernel or image["control"].lower() == image["probe"].lower()
                or not image.get("control_insts") or image["control_insts"].lower() != image.get("probe_insts", "").lower()):
            raise ValueError(f"{model} needs distinct images and identical instruction streams")
        power = read_json(power_path)
        if not power["power_log_readable"] or power["standby_observed"]:
            raise ValueError(f"{model} lacks an uninterrupted power log")
        platform_paths = [root / f"{model}.platform-{phase}.log" for phase in ("before", "after")]
        platform = [read_log(path) for path in platform_paths]
        modes = [POWER_MODE.search(source) for source, _ in platform]
        if any(mode is None for mode in modes) or modes[0][1].strip() != modes[1][1].strip():
            raise ValueError(f"{model} power mode is missing or changed")

        positions = {}
        for position in POSITIONS:
            paths = [root / f"{model}-{arm}-{position}.log" for arm in range(4)]
            arms = [parse_arm(path, kernel) for path in paths]
            dispatch = arms[0]["dispatch"]
            if any(arm["dispatch"] != dispatch for arm in arms[1:]):
                raise ValueError(f"{model} dispatch counts or transfer sizes changed at {position}")
            positions[position] = {
                "dispatch": {name: {"mib_per_call": mib, "calls_per_step": calls}
                             for name, (mib, calls) in dispatch.items()},
                "attention_dispatch": paired(arms, "attention_ms"),
                "submit_ahead_step": paired(arms, "step_ms"),
                "logs": {path.name: arm["sha256"] for path, arm in zip(paths, arms)},
            }
        models[model] = {"image": image, "power_mode": modes[0][1].strip(), "positions": positions,
                         "image_receipt_sha256": sha256(image_path.read_bytes()).hexdigest(),
                         "power_sha256": sha256(power_path.read_bytes()).hexdigest(),
                         "platform_logs": {path.name: digest for path, (_, digest) in zip(platform_paths, platform)}}
    return {"cli_sha256": (root / "cli.sha256").read_text(encoding="utf-8-sig").strip(), "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--control-bundles", type=Path,
                        help="re-hash images and instruction streams from the control and probe bundles")
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.control_bundles), indent=2))


if __name__ == "__main__":
    main()
