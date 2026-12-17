import re

with open(r'E:\coding\kuumoneko\HyperStrata-qwen4-port\terminal\serve\frontend.py', 'r') as f:
    content = f.read()

# Find boundaries
si = r'\ndef _inject_qwen4_flat_hint'
si_match = re.search(r'\n' + r'def _inject_qwen4_flat_hint\(messages: list\[dict\]\) -> bool:', content)
if not si_match:
    print(f"ERROR: Could not find start")
    exit(1)

ei_match = re.search(r'\n\n\ndef _normalize_bare_function_tag', content[si_match.start():])
if not ei_match:
    print(f"ERROR: Could not find end")
    exit(1)

# Build new function - write line by line avoiding any quoting issues
new_lines = [
    '',  # blank line before def
    'def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:',
    '    """#qwen4exp: flat tool-call format hint. Skips if already present."',
    '    HINT = ' + "'''",  # triple single quote start
]

# Build the HINT text - each line becomes part of the triple-quoted string
hint_text_parts = [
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
    "- read:          <tool_call>",
    "tool: read",
    "filePath: src/app.py",
    "offset: 10",
    "limit: 40",
    "</tool_call>",
    "- grep:          <tool_call>",
    "tool: grep",
    "pattern: hello",
    "path: .",
    "files: [\"*.py\"]",
    "</tool_call>",
    "- glob:          <tool_call>",
    "tool: glob",
    "path: src/",
    "pattern: \"*.py\"",
    "</tool_call>",
    "- edit:          <tool_call>",
    "tool: edit",
    "filePath: file.py",
    "<oldString>",
    "foo",
    "</oldString>",
    "<newString>",
    "bar",
    "</newString>",
    "</tool_call>",
    "- write:         <tool_call>",
    "tool: write",
    "filePath: new.txt",
    "<content>",
    "text here",
    "more text",
    "</content>",
    "</tool_call>",
    "- shell:         <tool_call>",
    "tool: shell",
    "cmd: echo hi",
    "</tool_call>",
    "- execute:       <tool_call>",
    "tool: execute",
    "code: print(1)",
    "</code>",
    "</tool_call>",
    "- question:      <tool_call>",
    "tool: question",
    "question: What is 2+2?",
    "</tool_call>",
    "- skill:        <tool_call>",
    "tool: skill",
    "id: my-skill",
    "</tool_call>",
    "- subagent:     <tool_call>",
    "tool: subagent",
    "prompt: explore the codebase",
    "</tool_call>",
    "- webfetch:     <tool_call>",
    "tool: webfetch",
    "url: https://example.com",
    "</tool_call>",
    "- websearch:    <tool_call>",
    "tool: websearch",
    "query: latest news",
    "</tool_call>",
]

# Add each hint line as a separate line in the triple-quoted string
for i, part in enumerate(hint_text_parts):
    # Escape backslashes and any remaining special chars
    escaped = part.replace('\\', '\\\\').replace("'", "\\'")
    if i == 0:
        new_lines.append(' ' + escaped)
    else:
        new_lines.append(' ' + escaped)

new_lines.append("'''")  # close triple quotes
new_lines.append('')
new_lines.append('    # Find the first system message and append the hint if tools are present')
new_lines.append('    for i, m in enumerate(messages):')
new_lines.append('        if not (isinstance(m, dict) and m.get("role") == "system"):')
new_lines.append('            continue')
new_lines.append('        msg_content = m.get("content", "")')
new_lines.append('        if isinstance(msg_content, list):')
new_lines.append('            if any(isinstance(p, dict) and p.get("type") == "text" and ("flat tool-call format" in str(p.get("text", "")) or "XML " in str(p.get("text", "")))')
new_lines.append('                   for p in msg_content):')
new_lines.append('                return True  # already done')
new_lines.append('            msg_content.insert(0, {"type": "text", "text": HINT})')
new_lines.append('            return True')
new_lines.append('        msg_content = str(msg_content or "")')
new_lines.append('        if "flat tool-call format" in msg_content or "XML " in msg_content:')
new_lines.append('            return True  # already done')
new_lines.append('        m["content"] = "\\n\\n" + HINT + ("\\n\\n" + msg_content.lstrip() if msg_content.strip() else "")')
new_lines.append('        return True')
new_lines.append('    # No system message: add one carrying the hint')
new_lines.append('    messages.insert(0, {"role": "system", "content": HINT})')
new_lines.append('    return True')
new_lines.append('')
new_lines.append('')

new_func = '\n'.join(new_lines)

# Replace
result = content[:si_match.start()] + new_func + '\n' + content[si_match.start()+ei_match.start():]
with open(r'E:\coding\kuumoneko\HyperStrata-qwen4-port\terminal\serve\frontend.py', 'w') as f:
    f.write(result)
print(f"Replaced. New file has {len(open(r'E:\coding\kuumoneko\HyperStrata-qwen4-port\terminal\serve\frontend.py').read().split(chr(10)))} lines")