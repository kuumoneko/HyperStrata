# This file contains the correct _inject_qwen4_flat_hint function
# We'll read it and insert into frontend.py

import re

with open(r'E:\coding\kuumoneko\HyperStrata-qwen4-port\terminal\serve\frontend.py', 'r') as f:
    content = f.read()

# Find boundaries - search for the def line
si_match = re.search(r'\n' + r'def _inject_qwen4_flat_hint\(messages: list\[dict\]\) -> bool:', content)
if not si_match:
    print(f"ERROR: Could not find start")
    exit(1)

ei_match = re.search(r'\n\n' + r'def _normalize_bare_function_tag', content[si_match.start():])
if not ei_match:
    print(f"ERROR: Could not find end")
    exit(1)

# Build the new function piece by piece
# Use raw strings and explicit concatenation to avoid ALL quoting issues

def q(s):
    """Wrap s in single quotes"""
    return "'" + s.replace("'", "\\'") + "'"

def dq(s):
    """Wrap s in double quotes"""
    return '"' + s.replace('"', '\\"') + '"'

# Build HINT using string concatenation with chr() for angle brackets
LB = chr(60)  # <
RB = chr(62)  # >
BS = chr(92)  # \

new_func_parts = [
    '',  # blank line
    'def ' + '_inject_qwen4_flat_hint(messages: list[dict]) -> bool:',
    ' ' * 4 + '"""' + '#qwen4exp: flat tool-call format hint. Skips if already present.' + '" ' * 3,
    ' ' * 4 + 'HINT = ' + "'" + "" + "'" + "",  # empty triple-quoted string placeholder
]

# Actually let me do this differently - build the ENTIRE hint text first, then write it out
hint_lines = [
    "You are an AI assistant that writes tool calls in a flat format inside " + LB + "tool_call" + RB + " tags.",
    "",
    "Write each call exactly like this: (no " + LB + "function=" + " or " + LB + "parameter=..." + " tags)",
    "" + LB + "tool_call" + RB,
    "tool: read",
    "filePath: file.txt",
    "" + RB + "tool_call" + LB + "",
    "",
    "For multi-line values (code, text payloads), use block tags:",
    "" + LB + "tool_call" + RB,
    "tool: write",
    "filePath: new.txt",
    "" + LB + "content" + RB,
    "line one",
    "line two",
    "" + RB + "content" + LB + "",
    "" + RB + "tool_call" + LB + "",
    "",
    "Rules: (first line: tool: NAME; then key: value lines; use " + LB + "key" + RB + "..." + LB + "/" + "key" + RB + " for multi-line strings)",
    "Examples:",
    "- read:           " + LB + "tool_call" + RB,
    "tool: read",
    "filePath: src/app.py",
    "offset: 10",
    "limit: 40",
    "" + RB + "tool_call" + LB + "",
    "- grep:           " + LB + "tool_call" + RB,
    "tool: grep",
    "pattern: hello",
    "path: .",
    'files: ["' + '*.py' + '"]',
    "" + RB + "tool_call" + LB + "",
    "- glob:           " + LB + "tool_call" + RB,
    "tool: glob",
    "path: src/",
    'pattern: "'*.py" + '"',
    "" + RB + "tool_call" + LB + "",
    "- edit:           " + LB + "tool_call" + RB,
    "tool: edit",
    "filePath: file.py",
    "" + LB + "oldString" + RB,
    "foo",
    "" + RB + "oldString" + LB + "",
    "" + LB + "newString" + RB,
    "bar",
    "" + RB + "newString" + LB + "",
    "" + RB + "tool_call" + LB + "",
    "- write:          " + LB + "tool_call" + RB,
    "tool: write",
    "filePath: new.txt",
    "" + LB + "content" + RB,
    "text here",
    "more text",
    "" + RB + "content" + LB + "",
    "" + RB + "tool_call" + LB + "",
    "- shell:          " + LB + "tool_call" + RB,
    "tool: shell",
    "cmd: echo hi",
    "" + RB + "tool_call" + LB + "",
    "- execute:        " + LB + "tool_call" + RB,
    "tool: execute",
    "code: print(1)",
    "" + LB + "/code" + RB,
    "" + RB + "tool_call" + LB + "",
    "- question:      " + LB + "tool_call" + RB,
    "tool: question",
    "question: What is 2+2?",
    "" + RB + "tool_call" + LB + "",
    "- skill:         " + LB + "tool_call" + RB,
    "tool: skill",
    "id: my-skill",
    "" + RB + "tool_call" + LB + "",
    "- subagent:      " + LB + "tool_call" + RB,
    "tool: subagent",
    "prompt: explore the codebase",
    "" + RB + "tool_call" + LB + "",
    "- webfetch:      " + LB + "tool_call" + RB,
    "tool: webfetch",
    "url: https://example.com",
    "" + RB + "tool_call" + LB + "",
    "- websearch:     " + LB + "tool_call" + RB,
    "tool: websearch",
    "query: latest news",
    "" + RB + "tool_call" + LB + "",
]

# Build the HINT string - use triple-quoted string with single quotes
hint_str = '\n'.join(hint_lines)

# Now build the complete function as a list of lines
func_lines = [
    '',  # blank line before def
    'def _inject_qwen4_flat_hint(messages: list[dict]) -> bool:',
    ' ' * 4 + '"""' + '#qwen4exp: flat tool-call format hint. Skips if already present.' + '" ' * 3,
    ' ' * 4 + 'HINT ' + '=' + ' ' + "'" + "*" * 3 + "'",  # triple single quote start
    ' ' * 4 + ' ' + "*" * 3 + "'" + "" + ":" + str(0),  # placeholder
]

# Actually this keeps getting more complex. Let me just do it simply:
# Write the ENTIRE function to a temp file and read it in

import os
tmp_path = r'E:\coding\kuumoneko\HyperStrata-qwen4-port\temp_func.py'

with open(tmp_path, 'w') as f:
    f.write('"""\n')
    for hl in hint_lines:
        f.write(hl + '\n')
    f.write('"""\n\n')
    
    # Read back the hint content (triple-quoted)
    f.write('    # Build HINT from the above block\n')
    f.write('    import sys\n')
    f.write('    # We need to write the HINT properly\n')
    pass

# Forget all that complexity. Let me take the SIMPLEST possible approach:
# Just fix the specific syntax error by changing the quoting style

# Read current file
with open(r'E:\coding\kuumoneko\HyperStrata-qwen4-port\terminal\serve\frontend.py', 'r') as f:
    text = f.read()

# The problem is that the HINT uses triple-quotes which may conflict with other strings
# Let's find where the HINT starts and ends and replace it properly

# Find the HINT definition area
hint_start = text.find("HINT =", si_match.start())
if hint_start < 0:
    print(f"ERROR: No HINT found")
    exit(1)

# Find the closing of the HINT - look for the next line after the last example
# The examples end with "latest news" followed by \n"""
hint_end_marker = '" ' * 3 + "\n" + "    #"  # triple-quote close + comment
hint_end_pos = text.find('" ' * 3 + "\n", hint_start)
if hint_end_pos < 0:
    print(f"ERROR: No HINT end found")
    exit(1)

print(f"HINT starts at {hint_start}, ends at approximately {hint_end_pos}")
print(f"Context around end: {text[hint_end_pos-20:hint_end_pos+50]}")