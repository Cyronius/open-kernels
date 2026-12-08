"""Check reasoning, tools, or visual prompts through a running Phlegm server."""

import argparse
import base64
import json
import re
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, route, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(base + route, data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=240) as response:
            return {"status": response.status, "body": json.load(response)}
    except HTTPError as error:
        return {"status": error.code, "body": json.load(error)}


def check_images(base, model, image_dir):
    answers = {}
    errors = []
    colors = ("red", "blue")
    formats = ("png", "jpeg", "webp")
    fixtures = [(color, fmt, image_dir / f"{color}.{fmt}") for fmt in formats for color in colors
                if fmt == "png" or any((image_dir / f"{other}.{fmt}").is_file() for other in colors)]
    for color, fmt, path in fixtures:
        key = color if fmt == "png" else f"{color}-{fmt}"
        if not path.is_file():
            errors.append(f"missing image fixture {path.name}")
            continue
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/{fmt};base64,{data}"}},
            {"type": "text", "text": "What color is the image? Answer with only the color."},
        ]
        result = request(base, "/v1/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": 12, "think": False,
            "messages": [{"role": "user", "content": content}],
        })
        answers[key] = result
        if result["status"] != 200:
            errors.append(f"{key} image returned HTTP {result['status']}")
            continue
        body = result["body"]
        text = body["choices"][0]["message"].get("content") or ""
        if text.strip().lower().rstrip(".") != color:
            errors.append(f"{key} image returned {text!r}")
        if body["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0):
            errors.append(f"{key} image reused a token-only prefix")
    return answers, errors


def check_video(base, model, image_dir):
    colors = ("red", "blue")
    urls = {
        color: "data:image/png;base64," + base64.b64encode((image_dir / f"{color}.png").read_bytes()).decode("ascii")
        for color in colors
    }
    answers = {}
    errors = []
    for order in (colors, colors[::-1]):
        frames = [
            {"url": urls[order[i // 2]], "timestamp_ms": i * 500}
            for i in range(4)
        ]
        name = "-".join(order)
        reply = request(base, "/v1/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": 24, "think": False,
            "messages": [{"role": "user", "content": [
                {"type": "video_frames", "video_frames": {"frames": frames}},
                {"type": "text", "text": "Which color appears first and which appears last? Give only the two colors in order."},
            ]}],
        })
        answers[name] = reply
        if reply["status"] != 200:
            errors.append(f"{name} video returned HTTP {reply['status']}")
            continue
        body = reply["body"]
        content = body["choices"][0]["message"].get("content") or ""
        if re.findall(r"\b(?:red|blue)\b", content.lower()) != list(order):
            errors.append(f"{name} video returned {content!r}")
        if body["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0):
            errors.append(f"{name} video reused a token-only prefix")
    return answers, errors


def check_reuse(base, model, expect_reuse):
    # A repeated chat has identical prompt IDs and an earlier conversation-end
    # mark. Changing the system prefix before the first block tests reset,
    # including when the bridge rounds the mark down to a block boundary.
    history = "\n".join(f"Archive note {i} records the shipment of two crates." for i in range(256))
    answers = {}
    errors = []
    for name, color in (("first", "red"), ("repeat", "red"), ("diverge", "blue")):
        header = "Harbor archive." if name == "diverge" else "Warehouse archive."
        messages = [
            {"role": "system", "content": f"{header} Follow the user's last instruction.\n{history}"},
            {"role": "user", "content": f"Answer with just the word {color}."},
        ]
        result = request(base, "/v1/chat/completions", {
            "model": model, "temperature": 0, "max_tokens": 16, "think": False, "messages": messages,
        })
        answers[name] = result
        if result["status"] != 200:
            errors.append(f"{name} returned HTTP {result['status']}")
            continue
        body = result["body"]
        answer = body["choices"][0]["message"].get("content") or ""
        if answer.strip().lower().rstrip(".") != color:
            errors.append(f"{name} returned {answer!r}")
        cached = body["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        if (cached > 0) != (expect_reuse and name == "repeat"):
            errors.append(f"{name} had unexpected cached token count {cached}")
    return answers, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:52676")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reasoning-tokens", type=int, default=1024)
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--image-dir", type=Path, help="check red and blue PNGs and any JPEG or WebP pairs")
    media.add_argument("--video-dir", type=Path, help="check both color orders as timestamped footage")
    media.add_argument("--reuse", choices=("on", "off"), help="check repeated chat with prompt reuse enabled or disabled")
    args = parser.parse_args()

    models = request(args.base, "/v1/models")
    model = models["body"]["data"][0]["id"]
    if args.image_dir or args.video_dir or args.reuse:
        if args.reuse:
            answers, errors = check_reuse(args.base, model, args.reuse == "on")
        elif args.video_dir:
            answers, errors = check_video(args.base, model, args.video_dir)
        else:
            answers, errors = check_images(args.base, model, args.image_dir)
        args.out.write_text(json.dumps({"model": model, "answers": answers, "errors": errors}, indent=2) + "\n",
                            encoding="utf-8")
        print(f"{model} " + (", ".join(errors) if errors else "passed the selected chat checks"))
        return bool(errors)
    route = "/v1/chat/completions"
    answers = {}
    errors = []
    think = request(args.base, route, {
        "model": model, "temperature": 0, "max_tokens": args.reasoning_tokens, "think": True,
        "messages": [{"role": "user", "content": "What is 21 times 7? Give the final answer as a number."}],
    })
    answers["reasoning"] = think
    if think["status"] != 200:
        errors.append(f"reasoning returned HTTP {think['status']}")
    else:
        message = think["body"]["choices"][0]["message"]
        if not (message.get("reasoning_content") or "").strip():
            errors.append("reasoning_content is empty")
        if not re.search(r"\b147\b", message.get("content") or ""):
            errors.append("final arithmetic answer is missing 147")

    tools = [{"type": "function", "function": {
        "name": "lookup_code",
        "description": "Find the code assigned to a city.",
        "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": False,
        },
    }}]
    messages = [{
        "role": "user",
        "content": "Use lookup_code to find the code for Berlin. After the tool returns, answer with only the code.",
    }]
    common = {
        "model": model, "temperature": 0, "max_tokens": 128, "think": False,
        "tools": tools,
    }
    reply = request(args.base, route, {**common, "messages": messages, "tool_choice": "required"})
    answers["tool_call"] = reply
    if reply["status"] != 200:
        errors.append(f"tool call returned HTTP {reply['status']}")
    else:
        choice = reply["body"]["choices"][0]
        assistant = choice["message"]
        calls = assistant.get("tool_calls") or []
        if choice.get("finish_reason") != "tool_calls" or len(calls) != 1:
            errors.append("expected a single structured tool call")
        else:
            call = calls[0]
            function = call["function"]
            try:
                call_args = json.loads(function["arguments"])
            except (TypeError, ValueError):
                call_args = None
            if function.get("name") != "lookup_code" or call_args != {"city": "Berlin"} or not call.get("id"):
                errors.append("tool call has an unexpected name, argument, or ID")
            else:
                messages.extend([
                    {"role": "assistant", "content": assistant.get("content") or "", "tool_calls": calls},
                    {"role": "tool", "tool_call_id": call["id"], "content": '{"code":"saffron"}'},
                ])
                followup = request(args.base, route, {**common, "messages": messages, "tool_choice": "none"})
                answers["tool_result"] = followup
                if followup["status"] != 200:
                    errors.append(f"tool result returned HTTP {followup['status']}")
                else:
                    final = followup["body"]["choices"][0]["message"]
                    if (final.get("content") or "").strip().lower().rstrip(".") != "saffron":
                        errors.append("final answer did not use the tool result")

    args.out.write_text(json.dumps({"model": model, "answers": answers, "errors": errors}, indent=2) + "\n",
                        encoding="utf-8")
    print(f"{model} " + (", ".join(errors) if errors else "passed reasoning and the tool round trip"))
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
