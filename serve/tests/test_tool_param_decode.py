"""Tool-call parameters are decoded by their declared schema: text stays text where a string is allowed."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.frontend import OutputParser, parse_tool_call  # noqa: E402

NULLABLE = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]}
TOOL = {"name": "write_note", "parameters": {"type": "object", "properties": {
    "path": NULLABLE,
    "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "only": {"anyOf": [{"type": "string"}]},
    "listed": {"type": ["string", "null"]},
    "plain": {"type": "string"},
    "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "n": {"type": "integer"},
    "free": {},
}}}


def call(name, value):
    return f"<function=write_note>\n<parameter={name}>\n{value}\n</parameter>\n</function>"


class ParseToolCall(unittest.TestCase):
    def arg(self, name, value):
        return parse_tool_call(call(name, value), TOOL).arguments[name]

    def test_nullable_string_stays_text(self):
        for name in ("path", "one", "only", "listed", "plain"):
            self.assertEqual(self.arg(name, "notes/x.txt"), "notes/x.txt", name)
            self.assertEqual(self.arg(name, "123"), "123", name)
            self.assertEqual(self.arg(name, "true"), "true", name)
            self.assertEqual(self.arg(name, '["a"]'), '["a"]', name)

    def test_null_is_null_only_where_null_is_a_type(self):
        for name in ("path", "one", "listed"):
            self.assertIsNone(self.arg(name, "null"), name)
        self.assertEqual(self.arg("only", "null"), "null")
        self.assertEqual(self.arg("plain", "null"), "null")

    def test_multiline_text(self):
        self.assertEqual(self.arg("path", "a\nb"), "a\nb")

    def test_non_text_types_are_json(self):
        self.assertEqual(self.arg("count", "7"), 7)
        self.assertIsNone(self.arg("count", "null"))
        self.assertEqual(self.arg("n", "5"), 5)
        self.assertEqual(self.arg("free", "[1, 2]"), [1, 2])

    def test_two_parameters(self):
        body = ("<function=write_note>\n<parameter=path>\nnotes/x.txt\n</parameter>\n"
                "<parameter=one>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, TOOL).arguments, {"path": "notes/x.txt", "one": "42"})

    def test_non_dict_properties_does_not_crash(self):
        from serve.tool_calls import _tool_properties
        for bad in (["a"], "foo", 1, True):
            with self.subTest(properties=bad):
                self.assertEqual(_tool_properties({"name": "f", "parameters": {"type": "object", "properties": bad}}),
                                 {})


class StreamedCall(unittest.TestCase):
    def run_parser(self, text, step):
        p = OutputParser(thinking=False, tools=[TOOL], stream_tools=True)
        pieces, calls = [], []
        events = []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        for e in events:
            if e.kind == "tool_args":
                pieces.append(e.text)
            elif e.kind == "tool_call":
                calls.append(e.call)
        return "".join(pieces), calls

    def check(self, name, value, want):
        text = "<tool_call>\n" + call(name, value) + "\n</tool_call>"
        for step in (1, 7, len(text)):
            streamed, calls = self.run_parser(text, step)
            self.assertEqual(json.loads(streamed), {name: want}, (name, value, step))
            self.assertEqual(calls[0].arguments, {name: want}, (name, value, step))

    def test_streamed_matches_final(self):
        self.check("path", "notes/x.txt", "notes/x.txt")
        self.check("path", "123", "123")
        self.check("path", "null", None)
        self.check("plain", "123", "123")
        self.check("n", "5", 5)
        self.check("count", "null", None)


class LiteralParameterClosers(unittest.TestCase):
    def test_grammar_accepted_parameter_values(self):
        # The same value shapes as test_tools in grammar_schema_test.cpp, before or after the other required argument.
        schema = {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "metric": {"type": "boolean"}}, "required": ["city", "metric"]}}
        metric = "<parameter=metric>\ntrue\n</parameter>\n"
        expected = {"metric": True}
        for value, last in (("ab</parameter> x", False), ("a\n</parameter>\nb", False), ("a</parameter> \t\nb", False),
                            ("ends with the tag\n</parameter>", True), ("<parameter=x>\n</parameter>\n</pre>", True),
                            ("x\n</parameter>\nmore", True), ("x</parameter>\u00a0</function>y", True),
                            ("x</parameter>\u3000<parameter=bogus>y", False),
                            ("x</parameter> \u2028</function>y", True), ("x</parameter>\x1c<parameter=z>y", False)):
            city = f"<parameter=city>\n{value}\n</parameter>\n"
            body = "<function=get_weather>\n" + (metric + city if last else city + metric) + "</function>"
            wanted = {**expected, "city": value}
            self.assertEqual(parse_tool_call(body, schema).arguments, wanted)
            text = "<tool_call>\n" + body + "\n</tool_call>"
            for step in (1, 7, len(text)):
                with self.subTest(value=value, step=step):
                    p = OutputParser(thinking=False, tools=[schema], stream_tools=True)
                    events = []
                    for i in range(0, len(text), step):
                        events += p.feed(text[i:i + step])
                    events += p.finish()
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), wanted)
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [wanted])
                    self.assertFalse([e for e in events if e.kind == "content" and e.text.strip()])


class MisspelledParameterTags(unittest.TestCase):
    SCHEMA = {"name": "get_file_contents", "parameters": {"type": "object", "properties": {
        "owner": {"type": "string"}, "repo": {"type": "string"}, "path": {"type": "string"},
        "start_line": {"type": "number"}}, "required": ["owner", "repo"]}}

    @staticmethod
    def body(tag, first="<parameter=owner>\nexample-org\n</parameter>\n"):
        return (f"<function=get_file_contents>\n{first}{tag}\ndocs/README.md\n</parameter>\n"
                "<parameter=repo>\nexample-repo\n</parameter>\n</function>")

    def test_the_call_is_refused(self):
        # the tag and its value went into the parameter before it, and the call looked whole (#135)
        for tag in ("<parameter path>", "<parameter/path>", '<parameter"path>', "<parameter 'path'>", "<parameter  path >",
                    "<parameter =path>", "<parameter\npath>", "<parameter name>", "<parameter:path>",
                    "<parameter " + "p" * 250 + ">"):
            for first in ("", "<parameter=owner>\nexample-org\n</parameter>\n", "<parameter=owner>\nexample-org</parameter>",
                          "<parameter=start_line>\n3\n</parameter>\n"):
                with self.subTest(tag=tag, first=first), self.assertRaisesRegex(ValueError, "malformed tool call"):
                    parse_tool_call(self.body(tag, first), self.SCHEMA)

    def test_a_lone_or_last_one_is_refused(self):
        for before in ("", "<parameter=owner>\nexample-org\n</parameter>\n"):
            for tag in ("<parameter path>", "<parameter =path>", '<parameter name="path">'):
                if before and "name=" in tag:
                    continue                                # behind a value it is text of that value
                with self.subTest(before=before, tag=tag), self.assertRaisesRegex(ValueError, "malformed tool call"):
                    parse_tool_call(f"<function=get_file_contents>\n{before}{tag}\nx\n</parameter>\n</function>", self.SCHEMA)

    def test_behind_xml_text_too(self):
        value = '<parameter name="a">1</parameter>\n<parameter b>2</parameter>'     # both closes are the text's own
        body = f"<function=get_file_contents>\n<parameter=owner>\n{value}\n</parameter>\n"
        self.assertEqual(parse_tool_call(body + "</function>", self.SCHEMA).arguments, {"owner": value})
        with self.assertRaisesRegex(ValueError, "malformed tool call"):
            parse_tool_call(body + "<parameter path>\nx\n</parameter>\n</function>", self.SCHEMA)

    def test_the_output_has_no_call(self):
        for tag, first in (("<parameter path>", "<parameter=owner>\nexample-org\n</parameter>\n"), ("<parameter path>", ""),
                           ("<parameter =path>", "<parameter=owner>\nexample-org\n</parameter>\n")):
            self.no_call("<tool_call>\n" + self.body(tag, first) + "\n</tool_call>")

    def no_call(self, text):
        for step in (1, 7, len(text)):
            with self.subTest(text=text, step=step):
                p = OutputParser(thinking=False, tools=[self.SCHEMA])
                events = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish()
                self.assertFalse([e for e in events if e.kind == "tool_call"])
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), text)

    def test_xml_text_stays_in_the_value(self):
        for value in ('<parameter name="a">1</parameter>\n<parameter name="b">2</parameter>', "a</parameter>\n<parameter/>",
                      "a</parameter>\n<parameter>b", "a</parameter>\n<parameters x>", "a <parameter path> b",
                      '1</parameter>\n<parameter style="b">2', '<parameter>1</parameter>\n<parameter b>2</parameter>',
                      '<parameter name="a/>b">1</parameter>\n<parameter name="c">2</parameter>',
                      "<parameter name='a>b'>1</parameter>\n<parameter name='c'>2</parameter>"):
            body = f"<function=get_file_contents>\n<parameter=owner>\n{value}\n</parameter>\n</function>"
            text = "<tool_call>\n" + body + "\n</tool_call>"
            self.assertEqual(parse_tool_call(body, self.SCHEMA).arguments, {"owner": value})
            for step in (1, 7, len(text)):
                with self.subTest(value=value, step=step):
                    p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
                    events = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish()
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"owner": value})
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"owner": value}])

    def test_many_xml_elements_parse_linearly(self):
        import time
        value = '<parameter x="a">1</parameter>' * 2000
        body = f"<function=get_file_contents>\n<parameter=owner>\n{value}\n</parameter>\n</function>"
        text = "<tool_call>\n" + body + "\n</tool_call>"
        t0 = time.monotonic()
        self.assertEqual(parse_tool_call(body, self.SCHEMA).arguments, {"owner": value})
        p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
        events = [e for i in range(0, len(text), 37) for e in p.feed(text[i:i + 37])] + p.finish()
        elapsed = time.monotonic() - t0
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"owner": value}])
        self.assertLess(elapsed, 1.0, f"XML-heavy parse took {elapsed:.2f}s")

    def test_responses_streaming_does_not_complete_refused_call(self):
        from serve.api.responses import Assembler, collect
        text = "<tool_call>\n" + self.body("<parameter path>") + "\n</tool_call>"
        for step in (1, 7, len(text)):
            with self.subTest(step=step):
                p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
                events = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish()
                asm = Assembler({"input": "hi"}, "basalt", 4, {}, False, rid="resp_refused")
                emitted = asm.start()
                for ev in events:
                    emitted += asm.feed(ev)
                emitted += asm.finish({"finish": "stop", "completion_tokens": 10})
                self.assertFalse([e for e in emitted if e["type"] == "response.function_call_arguments.done"])
                resp = collect(emitted)
                for item in resp["output"]:
                    if item["type"] == "function_call":
                        self.assertEqual(item["status"], "incomplete")
                msgs = [item for item in resp["output"] if item["type"] == "message"]
                self.assertEqual(msgs[0]["content"][0]["text"], text)


BARE = {"name": "log_visit", "parameters": {"type": "object", "properties": {
    "day": {"anyOf": [{"type": "number"}, {"type": "string"}]},
    "listed": {"type": ["number", "string"]},
    "nullable": {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]},
    "constrained": {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]},
}}}


class BareTypeUnion(unittest.TestCase):
    """A union of bare types decodes identically to the type list it spells: text stays text where string is allowed."""
    def check(self, name, value, want):
        body = f"<function=log_visit>\n<parameter={name}>\n{value}\n</parameter>\n</function>"
        self.assertEqual(parse_tool_call(body, BARE).arguments, {name: want}, (name, value))
        text = "<tool_call>\n" + body + "\n</tool_call>"
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[BARE], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {name: want}, (name, value, step))

    def test_bare_union_matches_type_list(self):
        for v in ("2026-12-10", "2026", "1.5", "null"):
            self.check("day", v, v)
            self.check("listed", v, v)
        self.check("nullable", "2026", "2026")
        self.check("nullable", "null", None)

    def test_constrained_branch_stays_json(self):
        self.check("constrained", "2026", 2026)
        self.check("constrained", '"2026-12-10"', "2026-12-10")


UNION = {"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                 "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                   "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}}


class UnionParameters(unittest.TestCase):
    """Parameters sent as a oneOf union are typed by the variant that declares them."""

    def test_each_variant_types_its_parameters(self):
        body = ("<function=automation>\n<parameter=mode>\ncreate\n</parameter>\n"
                "<parameter=name>\n123\n</parameter>\n<parameter=every>\n8\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "create", "name": "123", "every": 8})
        body = ("<function=automation>\n<parameter=mode>\nview\n</parameter>\n"
                "<parameter=id>\n42\n</parameter>\n</function>")
        self.assertEqual(parse_tool_call(body, UNION).arguments, {"mode": "view", "id": "42"})

    def test_streamed(self):
        text = ("<tool_call>\n<function=automation>\n<parameter=name>\n123\n</parameter>\n"
                "<parameter=every>\n8\n</parameter>\n</function>\n</tool_call>")
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[UNION], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"name": "123", "every": 8}, step)


REFS = {"name": "pin", "parameters": {"type": "object", "properties": {
    "plain": {"type": "string"},
    "sibling": {"$ref": "#/properties/plain"},
    "chained": {"$ref": "#/$defs/alias"},
    "choice": {"$ref": "#/$defs/choice"},
    "any_null": {"anyOf": [{"$ref": "#/$defs/text"}, {"type": "null"}]},
    "one_null": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/alias"}]},
    "nullable": {"$ref": "#/$defs/nullable"},
    "all": {"allOf": [{"$ref": "#/$defs/text"}]},
    "types": {"anyOf": [{"$ref": "#/$defs/plain"}, {"$ref": "#/$defs/int"}]},
    "int": {"$ref": "#/$defs/int"},
    "object": {"$ref": "#/$defs/object"},
    "empty": {"$ref": "#/$defs/empty"},
    "true": {"$ref": "#/$defs/true"},
    "dangling": {"$ref": "#/$defs/missing"},
    "loop": {"$ref": "#/$defs/loop"},
    "choice_null": {"anyOf": [{"$ref": "#/$defs/choice"}, {"type": "null"}]},
    "choices": {"anyOf": [{"$ref": "#/$defs/choice"}, {"const": "3"}]},
    "enums": {"anyOf": [{"$ref": "#/$defs/choice"}, {"$ref": "#/$defs/choice"}]},
    "consts": {"oneOf": [{"$ref": "#/$defs/one"}, {"$ref": "#/$defs/two"}]},
    "all_null": {"allOf": [{"$ref": "#/$defs/type_list"}]},
}, "$defs": {
    "plain": {"type": "string"},
    "text": {"type": "string", "minLength": 1},
    "alias": {"$ref": "#/$defs/text"},
    "choice": {"type": "string", "enum": ["1", "2"]},
    "one": {"type": "string", "const": "1"},
    "two": {"type": "string", "const": "2"},
    "type_list": {"type": ["string", "null"]},
    "nullable": {"anyOf": [{"$ref": "#/$defs/text"}, {"type": "null"}]},
    "int": {"type": "integer"},
    "object": {"type": "object", "properties": {"x": {"type": "integer"}}},
    "empty": {},
    "true": True,
    "loop": {"$ref": "#/$defs/loop"},
}}}


class RefParameters(unittest.TestCase):
    """A parameter declared through a $ref decodes as the grammar writes it: raw text where the target is a string."""

    def check(self, name, value, want, tool=REFS):
        body = f"<function=pin>\n<parameter={name}>\n{value}\n</parameter>\n</function>"
        text = "<tool_call>\n" + body + "\n</tool_call>"
        with self.subTest(name=name, value=value):
            self.assertEqual(parse_tool_call(body, tool).arguments, {name: want})
            for step in (1, 7, len(text)):
                p = OutputParser(thinking=False, tools=[tool], stream_tools=True)
                events = []
                for i in range(0, len(text), step):
                    events += p.feed(text[i:i + step])
                events += p.finish()
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {name: want})
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{name: want}])

    def test_ref_to_a_string_stays_text(self):
        for name in ("sibling", "chained", "any_null", "one_null", "nullable", "all", "all_null", "types"):
            for value in ("1.10", "1187654321098765433", "true", '"quoted"'):
                self.check(name, value, value)
        self.check("choice", "1", "1")

    def test_null_is_null_only_where_null_is_a_type(self):
        for name in ("any_null", "one_null", "nullable", "all_null"):
            self.check(name, "null", None)
        for name in ("sibling", "chained", "all"):
            self.check(name, "null", "null")

    def test_other_refs_stay_json(self):
        self.check("object", '{"x": 1}', {"x": 1})
        from serve.tool_calls import _tool_properties
        for name in ("int", "empty", "true", "dangling", "loop"):
            self.check(name, "7", 7)
            self.assertEqual(_tool_properties(REFS)[name], REFS["parameters"]["properties"][name])

    def test_choices_behind_a_union_ref_are_quoted(self):
        for name in ("choice_null", "choices", "enums", "consts"):
            self.check(name, '"1"', "1")
        self.check("choice_null", "null", None)

    def test_union_parameters_resolve_the_refs_the_grammar_keeps(self):
        # The flattened variants keep the definitions but not the union, so a ref into the union is any JSON value.
        tool = {"name": "pin", "parameters": {"oneOf": [{"properties": {
            "id": {"type": "string"},
            "kept": {"anyOf": [{"$ref": "#/$defs/text"}, {"type": "null"}]},
            "older": {"anyOf": [{"$ref": "#/definitions/text"}, {"type": "null"}]},
            "lost": {"anyOf": [{"$ref": "#/oneOf/0/properties/id"}, {"type": "null"}]}}}],
            "$defs": {"text": {"type": "string"}}, "definitions": {"text": {"type": "string"}}}}
        for name in ("kept", "older"):
            self.check(name, "1.10", "1.10", tool)
        self.check("lost", '"1.10"', "1.10", tool)


class StringOrObjectUnion(unittest.TestCase):
    SCHEMA = {"name": "Send", "parameters": {"type": "object", "properties": {"message": {"anyOf": [
        {"type": "string"}, {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "stop"}}},
            {"$ref": "#/$defs/approve"}]}]}},
        "$defs": {"approve": {"type": "object", "properties": {"type": {"const": "approve"}}}}}}

    def check(self, values, expected, schema=SCHEMA):
        params = "".join(f"<parameter=message>\n{v}\n</parameter>\n" for v in values)
        body = f"<function=Send>\n{params}</function>"
        wanted = {"message": expected}
        self.assertEqual(parse_tool_call(body, schema).arguments, wanted)
        wire = "<tool_call>\n" + body + "\n</tool_call>"
        for step in (1, 7, len(wire)):
            parser = OutputParser(thinking=False, tools=[schema], stream_tools=True)
            events = []
            for i in range(0, len(wire), step):
                events += parser.feed(wire[i:i + step])
            events += parser.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), wanted, step)
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [wanted], step)

    def test_raw_text_keeps_type(self):
        for value in ("a\n\n## b", "true", "42", "null", "[1]", "text with {braces}",
                      "{", "{ and } are\nbraces", "{draft} the README is out of date", "{{name}}", ""):
            self.check([value], value)
        self.check(['"{text}"'], "{text}")

    def test_brace_leading_raw_text_keeps_reopened_tag(self):
        self.check(["{draft}", "second"], "{draft}\n</parameter>\n<parameter=message>\nsecond")

    def test_object_keeps_type(self):
        self.check(['{"type": "stop"}'], {"type": "stop"})
        self.check(['{"type": "approve"}'], {"type": "approve"})
        # Repeated objects close separately, preserving the final object's type.
        self.check(['{"type": "stop"}', '{"type": "approve"}'], {"type": "approve"})
        self.check(['{ "type": "stop" }', '{ "type": "approve" }'], {"type": "approve"})

    def test_escaped_ref_resolves_to_decoded_key(self):
        for ref, name in (("a~1b", "a/b"), ("a~0b", "a~b"), ("a~01b", "a~1b")):
            schema = {"name": "Send", "parameters": {
                "type": "object",
                "$defs": {ref: {"type": "integer"},
                          name: {"type": "object", "properties": {"ok": {"type": "integer"}}}},
                "properties": {"message": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/" + ref}]}}}}
            self.check(["42"], "42", schema)
            self.check(['{"ok": 1}'], {"ok": 1}, schema)


class RepeatedNonStringParameters(unittest.TestCase):
    """A repeated non-string <parameter=X> closes at the first </parameter> instead of merging into a string (#523)."""

    SCHEMA = {"name": "Edit", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "old_string": {"type": "string"},
        "new_string": {"type": "string"}, "replace_all": {"type": "boolean"},
        "count": {"type": "integer"}}}}

    def test_repeated_boolean_and_integer(self):
        body = ("<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
                "<parameter=old_string>\nx\n</parameter>\n<parameter=new_string>\ny\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=count>\n3\n</parameter>\n"
                "<parameter=count>\n3\n</parameter>\n</function>")
        args = parse_tool_call(body, self.SCHEMA).arguments
        self.assertEqual(args, {"file_path": "/tmp/a.v", "old_string": "x", "new_string": "y",
                                "replace_all": False, "count": 3})
        self.assertIs(args["replace_all"], False)

    def test_streamed_repeated_boolean(self):
        text = ("<tool_call>\n<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n"
                "<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>")
        for step in (1, 7, len(text)):
            p = OutputParser(thinking=False, tools=[self.SCHEMA], stream_tools=True)
            events = []
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            parsed = json.loads(streamed)
            self.assertEqual(parsed, {"file_path": "/tmp/a.v", "replace_all": False}, step)
            self.assertIs(parsed["replace_all"], False, step)

    def test_string_param_still_keeps_reopened_tag(self):
        body = ("<function=Edit>\n<parameter=new_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n"
                "</function>")
        args = parse_tool_call(body, self.SCHEMA).arguments
        self.assertEqual(args["new_string"], "a\n</parameter>\n<parameter=new_string>\nb")


if __name__ == "__main__":
    unittest.main()
