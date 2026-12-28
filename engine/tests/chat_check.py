#!/usr/bin/env python3
"""chat_check.py — Hy4.1's reply parser streaming its tool calls live, without a GPU (tokenizers, jinja2):
  python3 engine/tests/chat_check.py --model <dir>     (<dir>: the checkpoint's tokenizer.json, generation_config.json)
Replies are written as ids the way the model draws them: the tags (<tool_calls>, <tool_call>, <arg_key>, …, the end)
as their token ids, every other letter BPE.
  C. live tool-call streaming (stream= on, Mia's 0048 / TensorFold's form of these tags; common server/toolcheck.py):
     a call, a long string value, typed values (integer, object, nullable string), a call without arguments, two calls
     (the second whole), a bare <tool_call>, a key twice (streamed twice, vLLM hy_v4's form), a broken block, a reply cut inside a value, tool_choice none
     — streamed id by id and three ids at a time: the same parse as not streamed, each call's pieces joined = its
     arguments byte for byte, no text between a call's header and its last piece; one call (max_calls) and not
     streamed: whole.
  R. response_format's grammar on the real vocabulary (xgrammar): the JSON after </think>, other text refused.
  --part C|R runs one part."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the model folder (or an export)
SERVER = os.path.join(ROOT, "server")
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common", "server")  # (tree layout; absent in an export)
sys.path[:0] = [SERVER] + ([COMMON] if os.path.isdir(COMMON) else [])
import proto  # noqa: E402  (the model's proto/ first; the tree's common proto/ joined to it)

if os.path.isdir(os.path.join(COMMON, "proto")):
    proto.__path__.append(os.path.join(COMMON, "proto"))
from proto import render as hr  # noqa: E402

hr.TEMPLATE = os.path.join(SERVER, "proto", "chat_template.jinja")  # (the model's copy, as usecases.py points it)
import chat  # noqa: E402
import chat_model as M  # noqa: E402
import toolcheck  # noqa: E402

FAILS = []
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"},
    "meta": {"type": "object"}, "note": {"type": ["string", "null"]}}}}},
         {"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}]
TAG = {"CALLS": M.CALLS, "CALLS_END": M.CALLS_END, "CALL": M.CALL, "CALL_END": M.CALL_END, "K": M.KEY,
       "KE": M.KEY_END, "V": M.VALUE, "VE": M.VALUE_END, "END": M.END, "THINK_END": M.THINK_END}


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def ids_of(c, parts):
    """a written reply: a list of strings, the tag names of TAG as their token ids, the rest BPE"""
    out = []
    for p in parts:
        out += [c.ids[TAG[p]]] if p in TAG else c.seg.encode_text(p)
    return out


def call(name, pairs):
    out = ["CALL", name]
    for k, v in pairs:
        out += ["K", k, "KE", "V", v, "VE"]
    return out + ["CALL_END"]


def part_c(c):
    c.ids.setdefault(M.END, c.seg.added[M.END])
    big = "".join(f'line {i}: "q" \\ <b>{chr(0x4e00 + i % 50)}</b> </arg_value> \t\n' for i in range(600))
    runs = [
        ("a call", ["Sure."] + ["CALLS"] + call("write_file", [("path", "a.md"), ("content", "hi\n")])
         + ["CALLS_END", "END"], "stop", 1),
        (f"a long string value ({len(big)} characters)", ["CALLS"] + call("write_file", [("path", "a/b.md"),
                                                                                       ("content", big)])
         + ["CALLS_END", "END"], "stop", 1),
        ("typed values", ["CALLS"] + call("write_file", [("mode", "644"), ("meta", '{"a": [1, 2]}'), ("note", "null"),
                                                         ("path", "x")]) + ["CALLS_END", "END"], "stop", 1),
        ("no arguments: whole", ["CALLS"] + call("ls", []) + ["CALLS_END", "END"], "stop", 0),
        ("two calls: the second whole", ["CALLS"] + call("write_file", [("path", "a")]) + ["\n"]
         + call("ls", [("x", "1")]) + ["CALLS_END", "END"], "stop", 1),
        ("a bare <tool_call>", call("write_file", [("path", "a")]) + ["END"], "stop", 1),
        ("an undeclared tool (passed)", ["CALLS"] + call("rm", [("p", "a")]) + ["CALLS_END", "END"], "stop", 1),
        ("a key twice (streamed twice, as vLLM's hy_v4; the parse keeps the later)", ["CALLS"] + call(
            "write_file", [("path", "a"), ("path", "b")]) + ["CALLS_END", "END"], "stop", 1,
         {0: '{"path": "a", "path": "b"}'}),
        ("a broken block (text between pairs): text", ["CALLS"] + ["CALL", "write_file", "K", "path", "KE", "V", "a",
                                                                   "VE", "junk", "CALL_END", "CALLS_END", "END"],
         "stop", 1),
        ("cut inside a value", ["Sure.", "CALLS"] + ["CALL", "write_file", "K", "content", "KE", "V", "abc def"],
         "length", 1),
    ]
    for name, parts, fin, want_live, *streamed in runs:
        ids = ids_of(c, parts)
        for step in (1, 3):
            bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, step=step, final=fin,
                                             streamed=streamed[0] if streamed else None)
            ok = not bad and st["live"] == want_live
            check(ok, f"C {name} (step {step}): {st}" + ("" if ok else f" — {bad[:2]}"))
        if name.startswith("a long"):
            check(st["pieces"] > 100, f"C long value: {st['pieces']} argument pieces (live, not one)")
    ids = ids_of(c, ["CALLS"] + call("write_file", [("path", "a")]) + ["CALLS_END", "END"])
    bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, max_calls=1)
    check(not bad and st["live"] == 0 and st["whole"] == 1, f"C one call (parallel_tool_calls false): whole {st}")
    bad, st = toolcheck.stream_check(M.Parser, c, ids, tools=TOOLS, suppress=True)
    check(not bad and st["live"] == 0 and st["whole"] == 0, f"C tool_choice none: no call {st}")
    ev = toolcheck.feed(M.Parser, c, ids, False, TOOLS, False, 1)
    check([k for k, _ in ev] == ["tool_delta", "tool"], f"C not streamed: the call whole {[k for k, _ in ev]}")


def part_r(c):
    """R. response_format's grammar on the real vocabulary (common toolcheck.rf_check, xgrammar): the answer — after
    </think> with thinking (the thinking free) — the schema's JSON and the end token taken, other text refused"""
    c.ids.setdefault(M.END, c.seg.added[M.END])
    cases = [("the JSON", ids_of(c, ['{"a": 5}', "END"]), True),
             ("JSON without the required key", ids_of(c, ['{"b": 5}', "END"]), False),
             ("text", ids_of(c, ["Hello", "END"]), False)]
    for name, ok in toolcheck.rf_check(c, len(c.grammar_vocab()[0]), cases):
        check(ok, f"R {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--part", choices=("C", "R"), help="one part only")
    a = ap.parse_args()
    c = chat.Chat(a.model)
    if a.part in (None, "C"):
        part_c(c)
    if a.part in (None, "R"):
        part_r(c)
    print(f"[chat_check] {'FAIL ' + str(len(FAILS)) if FAILS else 'all passed'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
