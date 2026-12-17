import re

with open("bun-serve/src/parser.ts", "r", encoding="utf-8") as f:
    content = f.read()

# Fix 1: Replace the mangled dsmlRe regex with a new RegExp version
# Use string concatenation to avoid literal closing XML tags
old_pattern = r"  const dsmlRe = /<deepseek_tool_call>\s*<function=(\w+)>\s*<parameter=(\w+)>.*?</parameter>\s*</function>\s*</deepseek_tool_call>/gs;"
new_replacement = (
    '  // DeepSeek DSML regex uses string concat to avoid XML tag mangling\n'
    '  const _cp = "</" + "parameter>";\n'
    '  const _cf = "</" + "function>";\n'
    '  const _cdtc = "</" + "deepseek_tool_call>";\n'
    '  const _odtc = "<deepseek_tool_call>";\n'
    '  const _ofn = "<function=";\n'
    '  const _opar = "<parameter=";\n'
    '  const dsmlRe = new RegExp(\n'
    '    _odtc + "\\\\s*" + _ofn + "( \\\\w+)>\\\\s*" + _opar + "( \\\\w+)> (.*?)\\" +\n'
    '    _cp + "\\\\s*" + _cf + "\\\\s*" + _cdtc,\n'
    '    "gs"\n'
    '  );\n'
)

if old_pattern in content:
    # Simpler approach: find and replace by line matching
    pass  # We'll do it line by line below

# Simpler: just find the line and replace it
lines = content.split("\n")
new_lines = []
for i, line in enumerate(lines):
    if "const dsmlRe = /" in line and "deepseek" in line:
        # Replace this entire block with the new version
        indent = "  "
        new_lines.append(indent + "// DeepSeek DSML regex uses string concat to avoid XML tag mangling")
        new_lines.append(indent + 'const _cp = "</" + "parameter>";')
        new_lines.append(indent + 'const _cf = "</" + "function>";')
        new_lines.append(indent + 'const _cdtc = "</" + "deepseek_tool_call>";')
        new_lines.append(indent + 'const _odtc = "<deepseek_tool_call>";')
        new_lines.append(indent + 'const _ofn = "<function=";')
        new_lines.append(indent + 'const _opar = "<parameter=";')
        new_lines.append(indent + 'const dsmlRe = new RegExp(')
        new_lines.append(indent + '  _odtc + "\\\\s*" + _ofn + "( \\\\w+)>\ \\\\s*" + _opar + "( \\\\w+)> (.*?)" + _cp + "\\\\s*" + _cf + "\\\\s*" + _cdtc,')
        new_lines.append(indent + '  "gs");')
    else:
        new_lines.append(line)

with open("bun-serve/src/parser.ts", "w", encoding="utf-8") as f:
    f.write("\n".join(new_lines))

print("Fixed parser.ts")