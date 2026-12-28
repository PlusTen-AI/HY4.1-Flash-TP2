"""Hy4.1 flash's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): the template's markers
(server/proto/chat_template.jinja = the checkpoint's, tencent/Hy4.1-flash-INT4 @ 511b3709), the efforts onto its
reasoning_effort, the content format and image placement as the official server hands them to the template, and the
reply parser — vLLM's hy_v4 reasoning and tool parsers (vLLM @ c5b74da, the model card's serving command
`--reasoning-parser hy_v4 --tool-call-parser hy_v4`), on token ids.

Content (vLLM's HYV4Renderer, renderers/hy_v4.py: the checkpoint's own template is served with content format
"string"): a message's text parts are joined by "\\n"; a user message's images go first, each its placeholder
(<｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>, the template's), "\\n" between them and before the text —
vLLM's string-format placement (renderers/chat_utils/chat_message.py get_full_multimodal_text_prompt, interleave off;
its "<image>" stand-in becomes those tokens, hy_v4/common/mm_preprocess.py). server/media.py expands each pad into the
picture's rows.

Efforts (the template knows reasoning_effort high — its default — and no_think): none / no_think / enable_thinking false
→ no_think; minimal, low → high with [thinking] budget_low; medium → high with budget_medium; high, xhigh, max or none
named → high with budget_high (0 = no budget, the default at every level).

Reply flow (vLLM's parsers, the tags on their token ids: a tag the model spells as BPE text is text — toolstd rule 6):
- reasoning (the prompt ends with an open <think>): up to </think>; a <think> it writes is dropped (the reasoning
  parser's streaming path); after </think> the content.
- content: with tools offered, <tool_calls> — or a bare <tool_call> before any <tool_calls> (vLLM recovers the
  envelope) — starts the tool block, the text before it stays content. Without tools the tags are text (they are not
  special tokens: vLLM's decoding keeps them).
- the block, parsed whole at its </tool_calls> as vLLM's strict extractor parses it (hy_v4_tool_parser.py
  _extract_tool_calls_strict, the parser's strict=True): as many <tool_call> as </tool_call>, every body
  NAME<arg_key>k</arg_key><arg_value>v</arg_value>… with a non-empty name (stripped), the argument tags balanced and
  nothing but whitespace between the pairs; text between calls is not checked; keys as written, values typed by the
  tool's schema (proto/tool_args.py, vLLM's _parse_value), dumped as JSON (ensure_ascii False); a later duplicate key
  wins. At least one call. Anything else — or a tool schema the typing trips on (e.g. a "type" that is a number) —
  → the block as content text and no calls (vLLM: the raw output, its except Exception). The text
  after the block is dropped (vLLM keeps only the content before it) — after a block returned as text it stays text.
- a call to a tool the request does not declare: passed, with a warning (vLLM does not check names).
- the reply's end (its end token, finish "stop") before </tool_calls>: a bare block gets the envelope closed (vLLM) — all
  calls closed → the calls, one left open → the block as text; a <tool_calls> block without its end → text (vLLM:
  "Malformed tool block wrapper"). The one-call stop (parallel_tool_calls false / named: the scheduler ends the reply
  at the first </tool_call>) closes the block there.
- cut by max_tokens (finish "length") inside a call: every call of the reply dropped, no block text, the content before
  kept, the finish staying "length" (ours, every engine's rule — vLLM would return the cut markup as content); every call closed
  when cut (only the envelope's end missing) → the calls.
- tool_choice "none": a block the model writes anyway is dropped (the common frame's rule).
Not streamed (or one call: parallel_tool_calls false / named) the block is sent when it is complete. Streamed with
tools, the block's first call goes out as it decodes (Mia's DeepSeek-V4.1 0048 and TensorFold's streaming of this
<arg_key> / <arg_value> form, common proto/stream.LiveCalls): its header once its name is whole (at its first
<arg_key>; a call without arguments: whole at the block's end), each pair's key at its <arg_value>, a value the typing
keeps as written (a string-only schema that does not admit null) as JSON-escaped pieces while it decodes, any other
when it closes (typed as above; a key written twice streams twice, as vLLM's hy_v4 streams it — JSON readers keep the
later value, as the parse does), the closing brace and the block's later calls at the block's end, where the parse
checks what went out (the pieces join to its arguments byte for byte; a block it refuses or a reply cut inside it: no
more pieces, a warning, the parse's events as they are).
Added tokens marked special (turn markers, …) never show in text. <｜hy_end｜> (generation_config eos 120025) ends the
reply. Stdlib only."""
import json

from proto.stream import Detok, LiveCalls, Pairs, add_call, call_id, esc, jkey, qlog
from proto.tokens import byte_level_vocab
from proto.tool_args import _allows_null, _get_arg_schema, _get_types, _parse_value

# ---- the template ---------------------------------------------------------------------------------------------------
HYTK = ":opensource"
START = f"<｜hy_start{HYTK}｜>"
MIDDLE = f"<｜hy_middle{HYTK}｜>"
END = f"<｜hy_end{HYTK}｜>"
THINK = f"<think{HYTK}>"
THINK_END = f"</think{HYTK}>"
CALLS = f"<tool_calls{HYTK}>"
CALLS_END = f"</tool_calls{HYTK}>"
CALL = f"<tool_call{HYTK}>"
CALL_END = f"</tool_call{HYTK}>"
KEY = f"<arg_key{HYTK}>"
KEY_END = f"</arg_key{HYTK}>"
VALUE = f"<arg_value{HYTK}>"
VALUE_END = f"</arg_value{HYTK}>"
GRAMMAR = (KEY, KEY_END, VALUE, VALUE_END)  # a call body's tags (Chat.ids: the parser reads them by id)
KNOWN_ROLES = ("system", "user", "assistant", "tool")  # roles the template compares against (others print their name)
# client chat_template_kwargs passed through (vLLM passes every one): the template's own switches
KWARGS = ("preserved_thinking", "raw_last_assistant", "fallback_strategy", "add_vision_id")
MSG_STARTS = (START,)  # the marker that opens every message (its role follows as text): the scheduler keeps a prefix
# checkpoint at the start of a prompt's last message (P146)
CONTENT_FORMAT = "string"  # vLLM's HYV4Renderer for the checkpoint's own template
MEDIA_TYPES = ("image_url", "image", "video_url", "video")


def prepare_message(m):
    """A user message whose content holds image parts (the common frame keeps them in a list, in authored order) →
    vLLM's string-format content: the pictures first, "\\n" between them and before the joined text (no text: only
    between them). Other messages as they are."""
    c = m.get("content")
    if not isinstance(c, list) or not any(isinstance(p, dict) and p.get("type") in MEDIA_TYPES for p in c):
        return m
    media = [p for p in c if isinstance(p, dict) and p.get("type") in MEDIA_TYPES]
    texts = [p["text"] if isinstance(p, dict) else p for p in c
             if not (isinstance(p, dict) and p.get("type") in MEDIA_TYPES)]
    out = []
    for i, p in enumerate(media):
        if i:
            out.append({"type": "text", "text": "\n"})
        out.append(p)
    if texts:
        out.append({"type": "text", "text": "\n" + "\n".join(texts)})
    return dict(m, content=out)


# ---- efforts --------------------------------------------------------------------------------------------------------
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
EFFORT_DEFAULT = "high"
OFF_CLOSES_THINK = False  # the template has an off value of its own (no_think)


def template_vars(thinking, level):
    """The template's reasoning_effort: high when thinking (level picks only the budget), else no_think."""
    return {"reasoning_effort": "high" if thinking else "no_think"}


def tool_kwargs(body, kw):
    """No template options from other request fields."""
    return kw


# ---- the reply parser -----------------------------------------------------------------------------------------------
# the block's tags as private characters while it is parsed (lone surrogates: decoded text never holds one)
_TAGS = (CALLS, CALLS_END, CALL, CALL_END, KEY, KEY_END, VALUE, VALUE_END)
_MARK = {t: chr(0xD800 + i) for i, t in enumerate(_TAGS)}
_UNMARK = {ord(v): k for k, v in _MARK.items()}
M_CALLS, M_CALLS_END, M_CALL, M_CALL_END, M_KEY, M_KEY_END, M_VALUE, M_VALUE_END = (_MARK[t] for t in _TAGS)


def grammar_vocab(chat):
    """response_format / P808 (common grammar.py; chat.py attaches it to the Chat): xgrammar's raw vocabulary — the
    byte-level BPE pieces' bytes, every added token (the tags, the end token …) bytes no text has
    (proto/tokens.byte_level_vocab) — and the end ids"""
    if getattr(chat, "_gvocab", None) is None:
        chat._gvocab = byte_level_vocab(chat.model_dir)
    return chat._gvocab, sorted(chat.eos)


class Broken(ValueError):
    pass


def _bodies(block):
    """vLLM's tool_call_regex findall (<tool_call>(.*?)</tool_call>, non-overlapping) on the block's text"""
    out, i = [], 0
    while True:
        a = block.find(M_CALL, i)
        if a < 0:
            return out
        b = block.find(M_CALL_END, a + 1)
        if b < 0:
            return out
        out.append(block[a + 1:b])
        i = b + 1


def _pairs(args):
    """vLLM's func_args_regex findall and its sub("") remainder: <arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>"""
    pairs, rest, i = [], [], 0
    while True:
        a = args.find(M_KEY, i)
        if a < 0:
            break
        b = args.find(M_KEY_END + M_VALUE, a + 1)  # (the lazy key group runs to the first </arg_key><arg_value>)
        if b < 0:  # no match from this <arg_key>: the regex moves on one character
            rest.append(args[i:a + 1])
            i = a + 1
            continue
        c = args.find(M_VALUE_END, b + 2)
        if c < 0:
            rest.append(args[i:a + 1])
            i = a + 1
            continue
        rest.append(args[i:a])
        pairs.append((args[a + 1:b], args[b + 2:c]))
        i = c + 1
    rest.append(args[i:])
    return pairs, "".join(rest)


def parse_block(block, schemas):
    """The block's text between its envelope tags (tags as markers) → [(name, arguments)], or Broken —
    vLLM's _extract_tool_calls_strict."""
    if block.count(M_CALL) != block.count(M_CALL_END):
        raise Broken("Malformed tool_call wrapper count.")
    bodies = _bodies(block)
    if block.count(M_CALL) != len(bodies):
        raise Broken("Malformed tool_call body.")
    calls = []
    for body in bodies:
        k = body.find(M_KEY)
        name, args = (body.strip(), "") if k < 0 else (body[:k].strip(), body[k:].strip())
        if not name:
            raise Broken("Empty function name in tool call.")
        if args.count(M_KEY) != args.count(M_KEY_END) or args.count(M_VALUE) != args.count(M_VALUE_END):
            raise Broken("Malformed argument tag count.")
        pairs, rest = _pairs(args)
        if rest.strip():
            raise Broken("Unparsed argument payload remains.")
        name = name.translate(_UNMARK)
        out = {}
        for key, value in pairs:
            key, value = key.translate(_UNMARK), value.translate(_UNMARK)
            out[key] = _parse_value(value, name, key, schemas)
        calls.append((name, out))
    if not calls:
        raise Broken("No valid tool calls extracted.")
    return calls


class _Live:
    """The first call of a block as it decodes (the module doc; Parser feeds it the block's text and tags in order):
    the parse's own reading — <tool_call> NAME <arg_key> k </arg_key><arg_value> v </arg_value> … </tool_call>, only
    blanks between the pairs; anything else or a name over 4096 characters stops the pieces (the parse at the block's
    end decides). A key written twice streams twice, as vLLM's hy_v4 streams it (hy_v4_tool_parser.py
    _extract_streaming_incremental: "Preserve duplicate occurrences; JSON consumers use the last value") — the parse
    keeps the later value at the first place; .streamed() gives the stream's whole arguments."""

    def __init__(self, live, index, schemas, bare):
        self.live, self.index, self.schemas, self.pairs = live, index, schemas, Pairs(live, index)
        self.stage = "name" if bare else "lead"
        self.name, self.key, self.raw, self.string = "", "", [], False
        self.parts = []  # the closed pairs' JSON text ("key": value), in order (a key twice: twice)

    def text(self, ev, txt):
        st = self.stage
        if not txt or st in ("lead", "off", "end"):
            return  # (text before the first <tool_call> is not read by the parse)
        if st == "name":
            self.name += txt
            if len(self.name) > 4096:
                self.stage = "off"
        elif st == "key":
            self.key += txt
        elif st == "value":
            self.raw.append(txt)
            if self.string:
                self.pairs.text(ev, txt)
        elif txt.strip() or st == "keyend":  # (between pairs only blanks; nothing between </arg_key> and <arg_value>)
            self.stage = "off"

    def tag(self, ev, m):
        st, nxt = self.stage, "off"
        if st in ("off", "end"):
            return
        if st == "lead" and m == M_CALL:
            nxt = "name"
        elif st == "name" and m == M_KEY:
            self.name = self.name.strip()
            if self.name:
                self.live.head(ev, self.index, self.name)
                nxt, self.key = "key", ""
        elif st == "key" and m == M_KEY_END:
            nxt = "keyend"
        elif st == "keyend" and m == M_VALUE:
            try:
                sc = _get_arg_schema(self.name, self.key, self.schemas)
                self.string = _get_types(sc) == {"string"} and not _allows_null(sc)
            except Exception:  # noqa: BLE001  (a schema the typing trips on: the parse refuses the block)
                self.stage = "off"
                return
            self.pairs.key(ev, self.key, self.string)
            nxt, self.raw = "value", []
        elif st == "value" and m == M_VALUE_END:
            if self.string:
                self.pairs.close(ev)
                self.parts.append(jkey(self.key) + '"' + esc("".join(self.raw)) + '"')
            else:
                try:
                    v = _parse_value("".join(self.raw), self.name, self.key, self.schemas)
                except Exception:  # noqa: BLE001
                    self.stage = "off"
                    return
                self.parts.append(jkey(self.key) + json.dumps(v, ensure_ascii=False))
                self.pairs.value(ev, json.dumps(v, ensure_ascii=False))
            nxt = "between"
        elif st == "between" and m in (M_KEY, M_CALL_END):
            nxt, self.key = ("key" if m == M_KEY else "end"), ""
        self.stage = nxt


    def streamed(self):
        """the stream's whole arguments once its call closed in the parse's form (None: not read to its end)"""
        return "{" + ", ".join(self.parts) + "}" if self.stage == "end" else None


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). tools: the request's tool list (None: tool tags stay text); suppress: tool_choice "none" (a block the
    model writes anyway is dropped); max_calls: parallel_tool_calls false / named → the first call only."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None, stream=False):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        # a streamed reply's calls as they decode (_Live): its tools offered, not suppressed, more than one call allowed
        self.live = LiveCalls(stream and self.tools is not None and not self.suppress and max_calls is None)
        self.lv, self.bdet = None, Detok(chat)
        self.schemas = [t["function"] for t in self.tools] if self.tools else None
        self.names = {t["function"]["name"] for t in self.tools or ()}
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat)
        self.ncall, self.max_calls = 0, max_calls
        self.block, self.bare = [], False  # the block's ids; whether a bare <tool_call> opened it
        ids = chat.ids
        self.mark = {ids[t]: _MARK[t] for t in _TAGS}

    def _text(self, ev, txt, kind=None):
        if txt:
            kind = kind or ("reasoning" if self.state == "reasoning" else "content")
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _block_text(self):
        """the block's ids as text, its tags as markers (special tokens skipped, as vLLM's decoding)"""
        out, run = [], []
        for t in self.block:
            m = self.mark.get(t)
            if m is None:
                run.append(t)
                continue
            if run:
                out.append(self.c.decode(run))
                run = []
            out.append(m)
        if run:
            out.append(self.c.decode(run))
        return "".join(out)

    def _open_call(self, text):
        """whether a call is still open at the block's end (a <tool_call> after the last </tool_call>)"""
        return text.rfind(M_CALL) > text.rfind(M_CALL_END)

    def _close(self, ev, end):
        """the block ends: end = "tag" (its </tool_calls>), "stop" (the reply's end token, or the one-call stop),
        "length" (max_tokens) → its calls, or its text as content, or nothing"""
        text = self._block_text()
        self.block, lv = [], self.lv
        if self.suppress:
            self.state = "after"
            return
        self.lv = None
        if end == "length" and (self._open_call(text) or M_CALL_END not in text):  # cut inside a call (or before the
            # first one): every call of the reply dropped, no block text
            if qlog:
                qlog.warn("parse", "tool call cut by max_tokens: every call of the reply dropped")
            self.live.drop("cut by max_tokens")
            self.state = "after"
            return
        one = end == "stop" and self.max_calls is not None and text.endswith(M_CALL_END)
        if end == "tag" or end == "length" or self.bare or one:
            body = text[1:] if not self.bare else text  # (after <tool_calls>; a bare block from its <tool_call>)
            if end == "tag":
                body = body[:-1]  # (its </tool_calls>)
            try:
                calls = parse_block(body, self.schemas)
            except Exception as e:  # noqa: BLE001  (Broken, or a schema the argument typing trips on: vLLM's except
                calls, why = None, str(e) or type(e).__name__  # Exception → the raw output too)
        else:
            calls, why = None, "Malformed tool block wrapper."
        if calls is None:
            if qlog:
                qlog.warn("parse", f"malformed tool block kept as text ({why})")
            self.live.drop("a block the parse refuses")
            self._text(ev, text.translate(_UNMARK), "content")
            self.state = "raw"
            return
        for name, args in calls:
            if name not in self.names and qlog:  # passed, as vLLM's hy_v4 passes it (no name check)
                qlog.warn("parse", f"tool call to {name!r}, which the request does not declare: passed through",
                          key=("parse", "undeclared"))
            if self.max_calls is not None and self.ncall >= self.max_calls:
                break
            if self.live.streamed(self.ncall):  # (its header and pieces went out: the rest, then the call — a key
                # written twice: the stream's own arguments, both occurrences, as vLLM's hy_v4 streams them)
                call = {"id": call_id(), "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                sa = lv.streamed() if lv is not None else None
                if sa is not None and sa != call["function"]["arguments"]:
                    self.live.tool(ev, self.ncall, call, sa)
                else:
                    self.live.done(ev, self.ncall, call)
            else:
                add_call(ev, self.ncall, name, args)
            self.ncall += 1
        self.state = "after"

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if st == "reasoning":
                if t == c.think_end:
                    self._text(ev, self.det.flush())
                    self.state = "content"
                elif t != c.think:  # (a <think> the reasoning writes is dropped, first or not)
                    self._text(ev, self.det.add([t]))
            elif st == "content":
                if self.tools is not None and t in (c.calls, c.call):
                    self._text(ev, self.det.flush())
                    self.state, self.block, self.bare = "block", [t], t == c.call
                    if self.live.on:  # (the block's first call as it decodes)
                        self.lv = _Live(self.live, self.ncall, self.schemas, self.bare)
                        self.bdet = Detok(c)
                else:
                    self._text(ev, self.det.add([t]))
            elif st == "block":
                self.block.append(t)
                if self.lv is not None:
                    m = self.mark.get(t)
                    if m is None:
                        self.lv.text(ev, self.bdet.add([t]))
                    else:
                        self.lv.text(ev, self.bdet.flush())
                        self.lv.tag(ev, m)
                if t == c.calls_end:
                    self._close(ev, "tag")
            elif st == "raw":  # after a block returned as text: the rest is content too (vLLM's raw output)
                self._text(ev, self.det.add([t]), "content")
            # "after": the text after the block is dropped (vLLM keeps only the content before it)
        if final:
            if self.state == "block":
                self._close(ev, "length" if final == "length" else "stop")
            self._text(ev, self.det.flush())
        return ev
