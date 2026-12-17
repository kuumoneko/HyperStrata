import re

with open('E:/coding/kuumoneko/HyperStrata-qwen4-port/terminal/serve/frontend.py', 'r') as f:
    content = f.read()

# Find the function boundaries
start_marker = 'def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:'
end_marker = '\n\n\ndef _normalize_bare_function_tag'

si = content.find(start_marker)
ei = content.find(end_marker, si)
if si < 0 or ei < 0:
    print(f"ERROR: si={si}, ei={ei}")
    exit(1)

# Build the new function body
# We'll construct it carefully to avoid any quoting issues
lines = []
lines.append('def ' + start_marker.split('(')[0] + '(' + start_marker.split('(')[1])
lines.append('    """#qwen4exp: flat tool-call format hint. Skips if already present."""')
lines.append('    HINT = ' + chr(39) + '' + chr(39))  # triple single quotes

# Now build the HINT content line by line
hint_lines = [
    "You are an AI assistant that writes tool calls in a flat format inside <tool_call> tags.",
    "",
    "Write each call exactly like this: (no <function=> or <parameter=...> tags)",
    "<tool_call>",
    "tool: read",
    "filePath: file.txt",
    "</tool_call>",
    "",
    "For multi-line values (code, text payloads), use block tags:",
    "<tool_call>",
    "tool: write",
    "filePath: new.txt",  
    "<content>",
    "line one",
    "line two",
    "</content>",
    "</tool_call>",
    "",
    "Rules: (first line: tool: NAME; then key: value lines; use <key>...</key> for multi-line strings)",
    "Examples:",
    "- read:         <tool_call>",
    "tool: read",
    "filePath: src/app.py",
    "offset: 10",
    "limit: 40",
    "</tool_call>",
    "- grep:         <tool_call>",
    "tool: grep",
    "pattern: hello",
    "path: .",
    "files: [\"*.py\"]",
    "</tool_call>",
    "- glob:         <tool_call>",
    "tool: glob",
    "path: src/",
    "pattern: \"*.py\"",
    "</tool_call>",
    "- edit:         <tool_call>",
    "tool: edit",
    "filePath: file.py",
    "<oldString>",
    "foo",
    "</oldString>",
    "<newString>",
    "bar",
    "</newString>",
    "</tool_call>",
    "- write:        <tool_call>",
    "tool: write",
    "filePath: new.txt",
    "<content>",
    "text here",
    "more text",
    "</content>",
    "</tool_call>",
    "- shell:        <tool_call>",
    "tool: shell",
    "cmd: echo hi",
    "</tool_call>",
    "- execute:      <tool_call>",
    "tool: execute",
    "code: print(1)",
    "</code>",
    "</tool_call>",
    "- question:     <tool_call>",
    "tool: question",
    "question: What is 2+2?",
    "</tool_call>",
    "- skill:       <tool_call>",
    "tool: skill",
    "id: my-skill",
    "</tool_call>",
    "- subagent:    <tool_call>",
    "tool: subagent",
    "prompt: explore the codebase",
    "</tool_call>",
    "- webfetch:    <tool_call>",
    "tool: webfetch",
    "url: https://example.com",
    "</tool_call>",
    "- websearch:   <tool_call>",
    "tool: websearch",
    "query: latest news",
    "</tool_call>",
]

# Build HINT as a single-quoted string with \n escapes
hint_body = '\\n'.join(hint_lines)
lines.append(f'    HINT = ' + chr(39)*3 + f'\\n{hint_body}' + chr(39)*3)

# Rest of the function
lines.append('')
lines.append('    # Find the first system message and append the hint if tools are present')
lines.append('    for i, m in enumerate(messages):')
lines.append('        if not (isinstance(m, dict) and m.get("role") == "system"):')
lines.append('            continue')
lines.append('        msg_content = m.get("content", "")')
lines.append('        if isinstance(msg_content, list):')
lines.append('            if any(isinstance(p, dict) and p.get("type") == "text" and ("flat tool-call format" in str(p.get("text", "")) or "XML " + chr(60) + "tool_call>" in str(p.get("text", "")))')
lines.append('                   for p in msg_content):')
lines.append('                return True  # already done')
lines.append('            msg_content.insert(0, {"type": "text", "text": HINT})')
lines.append('            return True')
lines.append('        msg_content = str(msg_content or "")')
lines.append('        if "flat tool-call format" in msg_content or "XML " + chr(60) + "tool_call>" in msg_content:')
lines.append('            return True  # already done')
lines.append('        m["content"] = "\\n\\n" + HINT + ("\\n\\n" + msg_content.lstrip() if msg_content.strip() else "")')
lines.append('        return True')
lines.append('    # No system message: add one carrying the hint')
lines.append('    messages.insert(0, {"role": "system", "content": HINT})')
lines.append('    return True')
lines.append('')
lines.append('')

new_func = '\n'.join(lines)

# Replace
result = content[:si] + new_func + '\n' + content[ei:]
with open('E:/coding/kuumoneko/HyperStrata-qwen4-port/terminal/serve/frontend.py', 'w') as f:
    f.write(result)
print(f"Replaced. New file has {len(open('E:/coding/kuumoneko/HyperStrata-qwen4-port/terminal/serve/frontend.py').read().split(chr(10)))} lines")