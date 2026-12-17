import re

with open('terminal/serve/frontend.py', 'r') as f:
    content = f.read()

# Find the function start and end
start_pattern = r'def _inject_qwen4_flat_hint\(messages: list\[dict\]\) -> bool:'
end_pattern = r'\n\n\ndef _normalize_bare_function_tag'

start_match = re.search(start_pattern, content)
if not start_match:
    print(f"ERROR: Could not find start at {start_pattern[:50]}")
    exit(1)
    
end_match = re.search(end_pattern, content[start_match.start():])
if not end_match:
    print(f"ERROR: Could not find end")
    exit(1)

# The new function body (without the def line itself)
new_func_body = '''
    r"""#qwen4exp: append a flat tool-call format reminder + few-shot examples to the system message so OpenCode sessions
    always produce the flat form inside <tool_call>.  Skips injection if already present to avoid duplicates."""
    HINT = (
        "You are an AI assistant that writes tool calls in a flat format inside <tool_call> tags.\\n"
        "Write each call exactly like this: (no <function=> or <parameter=...> tags)\\n"
        "<tool_call>\\n"
        "tool: read\\n"
        "filePath: file.txt\\n"
        "</tool_call>\\n\\n"
        "For multi-line values (code, text payloads), use block tags:\\n"
        "<tool_call>\\n"
        "tool: write\\n"
        "filePath: new.txt\\n"
        "<content>\\n"
        "line one\\n"
        "line two\\n"
        "</content>\\n"
        "</tool_call>\\n\\n"
        "Rules: (first line: tool: NAME; then key: value lines; use <key>...</key> for multi-line strings)\\n"
        "Examples:\\n"
        "- read:         <tool_call>\\ntool: read\\nfilePath: src/app.py\\noffset: 10\\nlimit: 40\\n</tool_call>\\n"
        "- grep:         <tool_call>\\ntool: grep\\npattern: hello\\npath: .\\nfiles: [\"*.py\"]\\n</tool_call>\\n"
        "- glob:         <tool_call>\\ntool: glob\\npath: src/\\npattern: \"*.py\"\\n</tool_call>\\n"
        "- edit:         <tool_call>\\ntool: edit\\nfilePath: file.py\\n<oldString>\\nfoo\\n</oldString>\\n<newString>\\nbar\\n</newString>\\n</tool_call>\\n"
        "- write:        <tool_call>\\ntool: write\\nfilePath: new.txt\\n<content>\\ntext here\\nmore text\\nwith blank line\\nand this is kept as data too\\n</content>\\n</tool_call>\\n"
        "- shell:        <tool_call>\\ntool: shell\\ncmd: echo hi\\n</tool_call>\\n"
        "- execute:      <tool_call>\\ntool: execute\\ncode: print(1)\\n</code>\\n</tool_call>\\n"
        "- question:    <tool_call>\\ntool: question\\nquestion: What is 2+2?\\n</tool_call>\\n"
        "- skill:       <tool_call>\\ntool: skill\\nid: my-skill\\n</tool_call>\\n"
        "- subagent:    <tool_call>\\ntool: subagent\\nprompt: explore the codebase\\n</tool_call>\\n"
        "- webfetch:    <tool_call>\\ntool: webfetch\\nurl: https://example.com\\n</tool_call>\\n"
        "- websearch:   <tool_call>\\ntool: websearch\\nquery: latest news\\n</tool_call>\\n"
    )

    # Find the first system message and append the hint if tools are present
    for i, m in enumerate(messages):
        if not (isinstance(m, dict) and m.get("role") == "system"):
            continue
        msg_content = m.get("content", "")
        if isinstance(msg_content, list):
            if any(isinstance(p, dict) and p.get("type") == "text" and ("flat tool-call format" in str(p.get("text", "")) or "XML <tool_call>" in str(p.get("text", "")))
                   for p in msg_content):
                return True  # already done
            msg_content.insert(0, {"type": "text", "text": HINT})
            return True
        msg_content = str(msg_content or "")
        if "flat tool-call format" in msg_content or "XML <tool_call>" in msg_content:
            return True  # already done
        m["content"] = f"\\n\\n{HINT}" + (f"\\n\\n{msg_content.lstrip()}" if msg_content.strip() else "")
        return True
    # No system message: add one carrying the hint
    messages.insert(0, {"role": "system", "content": HINT})
    return True


'''

# Build the replacement: def line + new_func_body
new_def_line = 'def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:\n'
replacement = new_def_line + new_func_body

# Replace
result = content[:start_match.start()] + replacement + '\n' + content[start_match.start()+end_match.start():]
with open('terminal/serve/frontend.py', 'w') as f:
    f.write(result)
print(f"Replaced. New file has {len(open('terminal/serve/frontend.py').read().split(chr(10)))} lines")
