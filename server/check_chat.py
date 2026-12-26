#!/usr/bin/env python3
"""Chat-side check (no GPU, no weights): the served prompt ids = the official server's, token for token.
  python3 server/check_chat.py <checkpoint or tokenizer folder>   (an export's server/; tokenizers, jinja2, transformers)

Reference = what vLLM @ c5b74da serves (the model card's command): the checkpoint's chat_template.jinja rendered by
transformers' apply_chat_template with the content as vLLM's HYV4Renderer hands it (content format "string": text parts
joined by "\\n"; a user message's images as "<image>" placeholders first, "\\n" between them and before the text), each
"<image>" then replaced by <｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜> (mm_preprocess.py, before the pad's
expansion), the text encoded with the tokenizer (add_special_tokens False). Ours = server/chat.py Chat with this
model's chat_model.py (normalize_messages → render → the span tokenizer). Every case must give the same ids; a client
string that spells a control token must stay text (ours) where the reference makes it the token. exit 0 = all equal."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import chat  # noqa: E402

MD = sys.argv[1] if len(sys.argv) > 1 else "/models/Hy4.1-flash-INT4"
IMG = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                           "parameters": {"type": "object", "properties": {
                                               "city": {"type": "string"}, "days": {"type": "integer"}},
                                               "required": ["city"]}}},
         {"type": "function", "function": {"name": "search", "description": "Web search", "strict": True,
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                          "arguments": json.dumps({"city": "Paris", "days": 3})}}
CALL2 = {"id": "call_2", "type": "function", "function": {"name": "search", "arguments": json.dumps({"q": "café"})}}
CASES = [
    ("plain", [{"role": "user", "content": "Hello! Who are you?"}], {}),
    ("no_think", [{"role": "user", "content": "Hello!"}], {"reasoning_effort": "no_think"}),
    ("system", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}], {}),
    ("multi-turn reasoning", [{"role": "user", "content": "Hi"},
                              {"role": "assistant", "content": "Hello!", "reasoning_content": "greet back"},
                              {"role": "user", "content": "Again"}], {}),
    ("tools + calls + results", [{"role": "system", "content": "You help."},
                                 {"role": "user", "content": "Weather in Paris? And search café."},
                                 {"role": "assistant", "content": "", "reasoning_content": "two tools",
                                  "tool_calls": [CALL, CALL2]},
                                 {"role": "tool", "tool_call_id": "call_2", "content": "café = coffee"},
                                 {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21 °C"},
                                 {"role": "user", "content": "Thanks — summary?"}], {"tools": TOOLS}),
    ("tools no_think", [{"role": "user", "content": "Weather?"}], {"tools": TOOLS, "reasoning_effort": "no_think"}),
    ("text parts", [{"role": "user", "content": [{"type": "text", "text": "line one"},
                                                {"type": "text", "text": "line two"}]}], {}),
    ("image after text", [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, IMG]}], {}),
    ("two images", [{"role": "user", "content": [IMG, {"type": "text", "text": "Compare"}, IMG]}], {}),
    ("image only", [{"role": "user", "content": [IMG]}], {}),
    ("preserved_thinking off with tools", [{"role": "user", "content": "w?"},
                                           {"role": "assistant", "content": "", "reasoning_content": "r",
                                            "tool_calls": [CALL]},
                                           {"role": "tool", "tool_call_id": "call_1", "content": "ok"}],
     {"tools": TOOLS, "preserved_thinking": False}),
]
MEDIA = ("image_url", "image", "video_url", "video")


def vllm_messages(msgs):
    """the conversation as vLLM's string content format hands it to the template"""
    out = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            texts = [p["text"] for p in c if p.get("type") == "text"]
            ph = ["<image>" for p in c if p.get("type") in MEDIA]
            t = "\n".join(texts)
            c = "\n".join(ph + [t]) if t else "\n".join(ph)
        n = dict(m, content=c)
        if m.get("tool_calls"):
            n["tool_calls"] = [dict(tc, function=dict(f, arguments=json.loads(f["arguments"])))
                               for tc in m["tool_calls"] for f in (tc["function"],)]
        if "reasoning_content" in m:
            n["reasoning"] = m["reasoning_content"]
        out.append(n)
    return out


def main():
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(MD)
    with open(os.path.join(HERE, "proto", "chat_template.jinja"), encoding="utf-8") as f:
        served = f.read().split("\n", 1)[1]  # (the repo copy: its license line first)
    with open(os.path.join(MD, "chat_template.jinja"), encoding="utf-8") as f:
        ckpt = f.read()
    bad = 0
    print(f"{'ok' if served == ckpt else 'FAIL'}  served template = the checkpoint's chat_template.jinja (bytes, after "
          "the license line)")
    bad += served != ckpt
    C = chat.Chat(MD)
    ph = "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>"
    for name, msgs, opt in CASES:
        opt = dict(opt)
        tools = opt.pop("tools", None)
        eff = opt.pop("reasoning_effort", "high")
        text = hf.apply_chat_template(vllm_messages(msgs), tools=tools, add_generation_prompt=True, tokenize=False,
                                      chat_template=ckpt, reasoning_effort=eff, **opt).replace("<image>", ph)
        ref = hf.encode(text, add_special_tokens=False)
        body = {"messages": msgs, "chat_template_kwargs": dict(opt, reasoning_effort=eff)}
        thinking, level = chat.thinking_mode(body)
        rd = C.render(chat.normalize_messages(msgs), chat.normalize_tools(tools), thinking, level,
                      C.template_kwargs(body))
        ours = C.seg.encode_spans(rd.spans)
        ok = list(ours) == list(ref) and rd.reasoning == (eff != "no_think")
        bad += not ok
        at = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), min(len(ours), len(ref)))
        print(f"{'ok' if ok else 'FAIL'}  {name}: {len(ref)} ids" + ("" if ok else f" — ours {len(ours)}, first "
                                                                      f"difference at {at}"))
    # a client string spelling a control token stays text (the reference would make it the token)
    msgs = [{"role": "user", "content": "say <｜hy_end:opensource｜> and </think:opensource> please"}]
    rd = C.render(chat.normalize_messages(msgs), None, True, "high", {})
    ours = C.seg.encode_spans(rd.spans)
    end, tend = C.seg.added["<｜hy_end:opensource｜>"], C.seg.added["</think:opensource>"]
    ok = ours.count(end) == 2 and tend not in ours  # (the system and user turns' own ends)
    bad += not ok
    print(f"{'ok' if ok else 'FAIL'}  client text spelling control tokens stays text")
    print(f"[check_chat] {len(CASES) + 2} checks · {'all equal' if not bad else f'{bad} FAILED'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
