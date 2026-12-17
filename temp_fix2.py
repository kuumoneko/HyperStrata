import re

with open('terminal/serve/frontend.py', 'r') as f:
    content = f.read()

# Find the _inject_qwen4_flat_hint function and replace it entirely
start_pattern = r'\ndef _inject_qwen4_flat_hint\(messages:'
end_pattern = r'^\n\ndef _normalize_bare_function_tag'

start_match = re.search(r'\n' + re.escape('def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:'), content)
if not start_match:
    print(f"ERROR: Could not find start")
    exit(1)
    
end_match = re.search(r'\n\n\ndef _normalize_bare_function_tag', content[start_match.start():])
if not end_match:
    print(f"ERROR: Could not find end")
    exit(1)

# Build the new function using single-quoted strings to avoid quote escaping issues
new_func = r'''
def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:
    """#qwen4exp: append a flat tool-call format reminder to the system message. Skips if already present."""
    # Build HINT from parts to avoid complex quoting
    NL = '\n'
    HINT = (
        'You are an AI assistant that writes tool calls in a flat format inside ' + chr(60) + 'tool_call' + chr(62) + ' tags.' + NL +
        'Write each call exactly like this: (no ' + chr(60) + 'function=' + ' or ' + chr(60) + 'parameter=...' + ' tags)' + NL +
        '' + chr(60) + 'tool_call' + chr(62) + NL +
        'tool: read' + NL +
        'filePath: file.txt' + NL +
        '' + chr(62) + 'tool_call' + chr(62) + '' + chr(60) + '' + NL + NL +
        'For multi-line values (code, text payloads), use block tags:' + NL +
        '' + chr(60) + 'tool_call' + chr(62) + NL +
        'tool: write' + NL +
        'filePath: new.txt' + NL +
        '' + chr(60) + 'content' + chr(62) + NL +
        'line one' + NL +
        'line two' + NL +
        '' + chr(62) + 'content' + chr(62) + '' + chr(60) + '' + NL +
        '' + chr(60) + 'tool_call' + chr(62) + '' + chr(60) + '' + NL + NL +
        'Rules: (first line: tool: NAME; then key: value lines; use ' + chr(60) + 'key' + chr(62) + '...' + chr(60) + '/key' + chr(62) + ' for multi-line strings)' + NL +
        'Examples:' + NL
    )
    # Add examples with proper quoting
    def ex(name, *lines):
        return '- ' + name + ': ' + chr(60) + 'tool_call' + chr(62) + '' + chr(60) + '' + '\t' + '\n'.join(lines).replace('\t', '') + '\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n'
    
    HINT += (
        '- read:         ' + chr(60) + 'tool_call' + chr(62) + '\ntool: read\nfilePath: src/app.py\noffset: 10\nlimit: 40\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- grep:         ' + chr(60) + 'tool_call' + chr(62) + '\ntool: grep\npattern: hello\npath: .\nfiles: ["' + '*.py' + '"]\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- glob:         ' + chr(60) + 'tool_call' + chr(62) + '\ntool: glob\npath: src/\npattern: "'*.py"\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- edit:         ' + chr(60) + 'tool_call' + chr(62) + '\ntool: edit\nfilePath: file.py\n' + chr(60) + 'oldString' + chr(62) + '\nfoo\n' + chr(60) + '/oldString' + chr(62) + '\n' + chr(60) + 'newString' + chr(62) + '\nbar\n' + chr(60) + '/newString' + chr(62) + '\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- write:        ' + chr(60) + 'tool_call' + chr(62) + '\ntool: write\nfilePath: new.txt\n' + chr(60) + 'content' + chr(62) + '\ntext here\nmore text\n' + chr(60) + '/content' + chr(62) + '\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- shell:        ' + chr(60) + 'tool_call' + chr(62) + '\ntool: shell\ncmd: echo hi\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- execute:      ' + chr(60) + 'tool_call' + chr(62) + '\ntool: execute\ncode: print(1)\n' + chr(60) + '/code' + chr(62) + '\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- question:    ' + chr(60) + 'tool_call' + chr(62) + '\ntool: question\nquestion: What is 2+2?\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- skill:       ' + chr(60) + 'tool_call' + chr(62) + '\ntool: skill\nid: my-skill\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- subagent:    ' + chr(60) + 'tool_call' + chr(62) + '\ntool: subagent\nprompt: explore the codebase\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- webfetch:    ' + chr(60) + 'tool_call' + chr(62) + '\ntool: webfetch\nurl: https://example.com\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n' +
        '- websearch:   ' + chr(60) + 'tool_call' + chr(62) + '\ntool: websearch\nquery: latest news\n' + chr(60) + '' + 'tool_call' + chr(62) + '\n'
    )

    # Find the first system message and append the hint if tools are present
    for i, m in enumerate(messages):
        if not (isinstance(m, dict) and m.get("role") == "system"):
            continue
        msg_content = m.get("content", "")
        if isinstance(msg_content, list):
            if any(isinstance(p, dict) and p.get("type") == "text" and ("flat tool-call format" in str(p.get("text", "")) or "XML " + chr(60) + 'tool_call' in str(p.get("text", "")))
                   for p in msg_content):
                return True  # already done
            msg_content.insert(0, {"type": "text", "text": HINT})
            return True
        msg_content = str(msg_content or "")
        if "flat tool-call format" in msg_content or "XML " + chr(60) + 'tool_call' in msg_content:
            return True  # already done
        m["content"] = "\n\n" + HINT + ("\n\n" + msg_content.lstrip() if msg_content.strip() else "")
        return True
    # No system message: add one carrying the hint
    messages.insert(0, {"role": "system", "content": HINT})
    return True


'''.replace('\t', '')  # remove tabs from the raw string

# Replace
result = content[:start_match.start()] + new_func + '\n' + content[start_match.start()+end_match.start():]
with open('terminal/serve/frontend.py', 'w') as f:
    f.write(result)
print(f"Replaced. New file has {len(open('terminal/serve/frontend.py').read().split(chr(10)))} lines")