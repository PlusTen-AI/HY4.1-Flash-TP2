#!/usr/bin/env python3
"""prompts.py — Hy4.1 flash prompts as token ids: the checkpoint's own chat_template.jinja (byte-identical to Hy4 flash's)
rendered with jinja2 (as transformers' apply_chat_template does: sandboxed env, trim_blocks, lstrip_blocks, loopcontrols,
tojson with ensure_ascii=False) and encoded with tokenizer.json (no special tokens added). reasoning_effort high
(thinking on). Carried over from HY4's tools/ref/prompts.py (branch HY4).
  python3 tools/ref/prompts.py <model_dir> <out.json> [gate|kl]
gate (default): ko_short (~100 tokens), en_tools (~1K: tools, a past tool call and its result) and doc_long (~4K: past
the indexer's 2,048 + the 512 window, so IndexPool really selects).
kl: the Engram BF16-vs-FP8 KL set (one run, answer tokens) — two prose (ko_prose, en_prose) and two code (code_write,
code_fix) single-turn questions."""
import hashlib
import json
import os
import sys
from datetime import datetime

from jinja2 import ext
from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def template_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[ext.loopcontrols])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise TemplateError(msg)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
    return env


def render(tmpl, messages, tools=None, **kw):
    return tmpl.render(messages=messages, tools=tools, add_generation_prompt=True, reasoning_effort="high", **kw)


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city: temperature, conditions, wind and humidity.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, optionally with the country, e.g. 'Paris, FR'."},
            "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit."}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_forecast", "description": "Daily weather forecast for the next days.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 10},
            "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city", "days"]}}},
    {"type": "function", "function": {
        "name": "search_events", "description": "Search public events (concerts, exhibitions, markets) in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "date": {"type": "string", "description": "ISO date, YYYY-MM-DD."},
            "category": {"type": "string", "enum": ["music", "art", "food", "sports", "any"]},
            "indoor_only": {"type": "boolean", "description": "Only events that take place indoors."}},
            "required": ["city", "date"]}}},
    {"type": "function", "function": {
        "name": "convert_currency", "description": "Convert an amount between two currencies at today's rate.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from": {"type": "string", "description": "ISO 4217 code."},
            "to": {"type": "string", "description": "ISO 4217 code."}}, "required": ["amount", "from", "to"]}}},
]

WEATHER = {"city": "Paris, FR", "unit": "c", "observed_at": "2026-11-27T09:00:00+01:00", "temperature": 6.5,
           "feels_like": 3.9, "conditions": "light rain", "wind_kph": 18, "wind_dir": "SW", "humidity": 87,
           "precip_mm_last_hour": 0.6, "visibility_km": 8}
FORECAST = {"city": "Paris, FR", "unit": "c", "days": [
    {"date": "2026-11-27", "min": 4, "max": 8, "conditions": "rain showers", "precip_chance": 80},
    {"date": "2026-11-28", "min": 3, "max": 9, "conditions": "cloudy", "precip_chance": 30},
    {"date": "2026-11-29", "min": 2, "max": 10, "conditions": "sunny intervals", "precip_chance": 10}]}
EVENTS = {"city": "Paris, FR", "date": "2026-11-28", "results": [
    {"name": "Winter Lights at the Jardin des Plantes", "category": "art", "indoor": False,
     "time": "18:00-23:00", "price_eur": 18},
    {"name": "Marché de Noël, La Défense", "category": "food", "indoor": False, "time": "11:00-21:00", "price_eur": 0},
    {"name": "Impressionists and the City, Musée d'Orsay", "category": "art", "indoor": True,
     "time": "09:30-18:00", "price_eur": 16},
    {"name": "Jazz night at Le Duc des Lombards", "category": "music", "indoor": True, "time": "20:00-23:30",
     "price_eur": 32}]}


def convs(readme):
    ko = ("다음 주말에 부모님, 초등학생 아이 둘과 함께 부산으로 2박 3일 여행을 가려고 해. 서울역에서 KTX를 탈 생각인데, "
          "서울에서 부산까지 KTX로 보통 얼마나 걸려? 그리고 아이들이 지치지 않으려면 토요일 몇 시쯤 출발하는 기차가 "
          "좋을지, 미리 예매해야 하는지도 짧게 알려줘.")
    tool_turn = [
        {"role": "system", "content": "You are a helpful travel assistant. Use the tools when they help, and answer "
                                      "in plain English with concrete numbers."},
        {"role": "user", "content": "I'm in Paris today and tomorrow with my two kids. What's the weather right now "
                                    "in celsius, what does the weekend look like, and is there something fun we can "
                                    "do tomorrow evening that isn't too expensive? Also, how much is 50 euros in "
                                    "US dollars?"},
        {"role": "assistant", "reasoning": "The user wants current weather, a short forecast, events tomorrow and a "
                                           "currency conversion. I can call all four tools at once.",
         "content": "",
         "tool_calls": [
             {"id": "call_1", "type": "function", "function": {"name": "get_weather",
                                                                "arguments": {"city": "Paris, FR", "unit": "c"}}},
             {"id": "call_2", "type": "function", "function": {"name": "get_forecast",
                                                                "arguments": {"city": "Paris, FR", "days": 3,
                                                                              "unit": "c"}}},
             {"id": "call_3", "type": "function", "function": {"name": "search_events",
                                                                "arguments": {"city": "Paris, FR",
                                                                              "date": "2026-11-28",
                                                                              "category": "any"}}},
             {"id": "call_4", "type": "function", "function": {"name": "convert_currency",
                                                                "arguments": {"amount": 50, "from": "EUR",
                                                                              "to": "USD"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(WEATHER, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(FORECAST, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_3", "content": json.dumps(EVENTS, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_4",
         "content": json.dumps({"amount": 50, "from": "EUR", "to": "USD", "rate": 1.0812, "result": 54.06})},
    ]
    question = ("\n\nBased only on the document above, explain in three sentences what the Engram module does in this "
                "model and on which layers it sits.")
    return {
        "ko_short": dict(messages=[{"role": "user", "content": ko}]),
        "en_tools": dict(messages=tool_turn, tools=TOOLS),
        "doc_long": dict(doc=readme, question=question),
    }


def kl_convs():
    u = lambda t: dict(messages=[{"role": "user", "content": t}])  # noqa: E731
    return {
        "ko_prose": u("요즘 회사에서 하루 종일 회의에 시달려서 정작 집중해서 일할 시간이 없어. 회의를 줄이면서도 팀과 소통이 "
                      "끊기지 않게 하려면 어떻게 해야 할지, 내가 내일부터 바로 해 볼 수 있는 방법 위주로 정리해 줘."),
        "en_prose": u("Explain to a curious twelve-year-old why the sky is blue during the day but turns red and orange "
                      "at sunset, and why clouds look white. Use one everyday comparison and keep it to a few short "
                      "paragraphs."),
        "code_write": u("Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> "
                        "list[tuple[int, int]]` that merges overlapping or touching intervals and returns them sorted. "
                        "Include a docstring, handle the empty list, and add three small doctest examples. Then state "
                        "its time and space complexity."),
        "code_fix": u("This JavaScript function should return the average of the numbers in an array, but it gives "
                      "wrong results and sometimes NaN. Find every bug, explain each one in a sentence, and give the "
                      "fixed code.\n\n```js\nfunction average(nums) {\n  let sum;\n  for (let i = 0; i <= nums.length; "
                      "i++) {\n    sum += nums[i];\n  }\n  return sum / nums.length - 1;\n}\n```"),
    }


def main():
    model, out = sys.argv[1], sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else "gate"
    tpath = os.path.join(model, "chat_template.jinja")
    src = open(tpath, encoding="utf-8").read()
    print(f"[prompts] template sha256 {hashlib.sha256(src.encode()).hexdigest()[:16]} · tokenizer sha256 "
          f"{hashlib.sha256(open(os.path.join(model, 'tokenizer.json'), 'rb').read()).hexdigest()[:16]}")
    tmpl = template_env().from_string(src)
    tok = Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    readme = open(os.path.join(model, "README.md"), encoding="utf-8").read()
    readme = readme[readme.index("## Model Introduction"):]  # skip the badges / table of contents
    res = {}
    for name, kw in (convs(readme) if which == "gate" else kl_convs()).items():
        if "doc" in kw:
            # the longest prefix of whole lines that keeps the prompt at ≤ 4,200 tokens
            lines, lo, hi = kw["doc"].split("\n"), 1, None
            hi = len(lines)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                n = len(enc(render(tmpl, [{"role": "user", "content": "\n".join(lines[:mid]) + kw["question"]}])))
                lo, hi = (mid, hi) if n <= 4200 else (lo, mid - 1)
            text = render(tmpl, [{"role": "user", "content": "\n".join(lines[:lo]) + kw["question"]}])
        else:
            text = render(tmpl, kw["messages"], kw.get("tools"))
        ids = enc(text)
        res[name] = ids
        print(f"[prompts] {name}: {len(ids)} tokens · head {tok.decode(ids[:6], skip_special_tokens=False)!r} · "
              f"tail {tok.decode(ids[-10:], skip_special_tokens=False)!r}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
