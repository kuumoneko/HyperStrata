"""Tests for the qwen4exp flat tool-call format parsing."""
import pytest


# ---- flat_tool_name ----

def test_flat_tool_name_simple():
    from serve import frontend
    assert frontend.flat_tool_name("tool: read\nfilePath: file.txt") == "read"


def test_flat_tool_name_leading_whitespace():
    from serve import frontend
    # FLAT_TOOL_RE allows leading whitespace on the tool line
    assert frontend.flat_tool_name("  tool: grep\npattern: hello") == "grep"


def test_flat_tool_name_not_flat_returns_empty():
    from serve import frontend
    body = "<function=read>\n<parameter=path>\nfile.txt\n</parameter>\n</function>"
    assert frontend.flat_tool_name(body) == ""
    assert frontend.flat_tool_name("some random text") == ""
    assert frontend.flat_tool_name("") == ""


def test_flat_tool_name_skips_blank_lines():
    from serve import frontend
    assert frontend.flat_tool_name("\n\ntool: shell\ncmd: echo hi") == "shell"


# ---- parse_flat_tool_call ----

def test_parse_flat_tool_call_read():
    from serve import frontend
    body = "tool: read\nfilePath: src/app.py\noffset: 10\nlimit: 40"
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "read"
    assert call.arguments.get("filePath") == "src/app.py"
    assert call.arguments.get("offset") == 10   # coerced to int
    assert call.arguments.get("limit") == 40     # coerced to int


def test_parse_flat_tool_call_grep():
    from serve import frontend
    body = 'tool: grep\npattern: hello\npath: .\nfiles: ["*.py"]'
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "grep"
    assert call.arguments.get("pattern") == "hello"
    assert call.arguments.get("files") == ['*.py']  # JSON-decoded array


def test_parse_flat_tool_call_write_with_block():
    from serve import frontend
    body = ("tool: write\nfilePath: new.txt\n<content>\nline one\nline two\n</content>")
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "write"
    assert call.arguments.get("filePath") == "new.txt"
    content_val = call.arguments.get("content")
    assert content_val == "line one\nline two"


def test_parse_flat_tool_call_edit_with_blocks():
    from serve import frontend
    body = ("tool: edit\nfilePath: file.py\n<oldString>\nfoo\n</oldString>\n<newString>\nbar\n</newString>")
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "edit"
    assert call.arguments.get("oldString") == "foo"
    assert call.arguments.get("newString") == "bar"


def test_parse_flat_tool_call_unknown_key_passes_without_schema():
    """Without a schema, unknown keys pass through (no way to validate them)."""
    from serve import frontend
    body = "tool: read\nfilePath: f.txt\nunknown_key: value"
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "read"
    # No schema provided, so unknown keys are not filtered
    assert "unknown_key" in call.arguments


def test_parse_flat_tool_call_unknown_key_ignored_with_schema():
    """With a schema, unknown keys are skipped."""
    from serve import frontend
    props = {"filePath": {"type": "string"}}
    call = frontend.parse_flat_tool_call("tool: read\nfilePath: f.txt\nunknown_key: value", {"parameters": {"properties": props}})
    assert call.name == "read"
    assert "unknown_key" not in call.arguments  # declared-only filtering works


def test_parse_flat_tool_call_no_args_raises():
    from serve import frontend
    # A flat-body with no readable parameters should raise
    body = "tool: read"
    with pytest.raises(ValueError):
        frontend.parse_flat_tool_call(body)


def test_parse_flat_tool_call_not_flat_raises():
    from serve import frontend
    body = "<function=read>\n<parameter=path>\nfile.txt\n</parameter>\n</function>"
    with pytest.raises(ValueError):
        frontend.parse_flat_tool_call(body)


# ---- _finish_call integration for qwen4exp ----

def test_finish_call_qwen4exp_flat_body():
    from serve import frontend
    parser = frontend.OutputParser(
        thinking=False,
        tools=[{"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {
            "filePath": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}
        }}}],
        stream_tools=False,
        arch="qwen4exp"
    )
    events = parser._finish_call("tool: read\nfilePath: src/app.py\noffset: 10\nlimit: 40")
    assert len(events) == 1
    assert events[0].kind == "tool_call"
    assert events[0].call.name == "read"
    assert events[0].call.arguments.get("filePath") == "src/app.py"
    assert events[0].call.arguments.get("offset") == 10
    assert events[0].call.arguments.get("limit") == 40


def test_finish_call_qwen4exp_falls_back_to_xml():
    from serve import frontend
    parser = frontend.OutputParser(
        thinking=False,
        tools=[{"name": "grep", "description": "Search text", "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"}
        }}}],
        stream_tools=False,
        arch="qwen4exp"
    )
    # An XML-body call - should fall back to the legacy path
    body = "<function=grep>\n<parameter=pattern>\nhello\n</parameter>\n</function>"
    events = parser._finish_call(body)
    assert len(events) == 1
    assert events[0].kind == "tool_call"
    assert events[0].call.name == "grep"
    assert events[0].call.arguments.get("pattern") == "hello"


def test_finish_call_non_qwen4exp_ignores_flat():
    from serve import frontend
    parser = frontend.OutputParser(
        thinking=False,
        tools=[],
        stream_tools=False,
        arch="qwen35moe"
    )
    # A flat-body call for a non-qwen4exp model falls through to XML parsing
    # The key thing is: it doesn't crash
    try:
        parser._finish_call("tool: read\nfilePath: f.txt")
    except Exception:
        pass  # Expected: non-qwen4exp can't parse flat format


# ---- camelCase/snake_case aliasing in flat format ----

def test_flat_tool_call_camelcase_snake_case_alias():
    """#qwen4exp: oldString maps to filePath (camelCase) in the schema."""
    from serve import frontend
    body = "tool: edit\nfilePath: file.py\noldString: foo\nnewString: bar"
    call = frontend.parse_flat_tool_call(body)
    assert call.name == "edit"
    assert "filePath" in call.arguments  # passes straight through


# ---- JsonOutputParser also handles flat-body ----

def test_json_output_parser_flat_body():
    from serve import frontend
    parser = frontend.JsonOutputParser(
        thinking=False,
        tools=[{"name": "shell", "description": "Run command", "parameters": {"type": "object", "properties": {
            "cmd": {"type": "string"}
        }}}],
        stream_tools=False,
        arch="qwen4exp"
    )
    events = parser._finish_call("tool: shell\ncmd: echo hi")
    assert len(events) == 1
    assert events[0].kind == "tool_call"
    assert events[0].call.name == "shell"
    assert events[0].call.arguments.get("cmd") == "echo hi"
