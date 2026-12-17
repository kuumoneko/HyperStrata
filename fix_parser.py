import re

with open("bun-serve/src/parser.ts", "r", encoding="utf-8") as f:
    content = f.read()

# Fix 1: Replace the mangled comment (split into two lines)
# Use chr() to build the exact string we're looking for
open_tag = chr(60) + "/" + "think" + chr(62)
search_text = "skip past `" + chr(10) + open_tag + "`"
if search_text in content:
    content = content.replace(search_text, "skip past close tag")
    print("Fixed: mangled comment")
else:
    # Try with different newline chars
    content = re.sub(r'skip past `[^\n]*\n</think>`', 'skip past close tag', content)
    if re.search(r'skip past `[^\n]*\n</think>`', content):
        print("WARN: Still could not find mangled comment")
    else:
        print("Fixed: mangled comment (alt)")

# Fix 2: Replace the dsmlRe regex line
# We need to avoid having those closing tags literally in our output
# Strategy: read the file, find the line, replace it using only safe characters
lines = content.split("\n")
new_lines = []
for line in lines:
    if "const dsmlRe = /<" in line and "deepseek" in line:
        # Build replacement using only ASCII-safe construction
        lt = chr(60)   # <
        bs = chr(92)   # \
        dq = chr(34)   # "
        
        # The regex pattern parts that are safe:
        # <deepseek_tool_call>\s*<function=(\w+)>\s*<parameter=(\w+)>(.*?)
        # Then the closing parts which cause mangling:
        # </parameter>\s*</function>\s*</deepseek_tool_call>
        
        # So we construct the full regex at TS runtime using string concat
        # for just the closing parts.
        
        # Actually, let's do something even simpler: build the ENTIRE regex
        # from parts where EVERYTHING uses string concat.
        
        # But that's way too verbose. Simpler: use a character class approach
        # or just escape differently.
        
        # Simplest fix: use new RegExp with string concat for the closing parts
        new_lines.append('  // DeepSeek DSML - regex built from parts')
        new_lines.append(f'  const _cp = "{lt}{bs}/" + "parameter>{dq};')
        new_lines.append(f'  const _cf = "{lt}{bs}/" + "function>{dq};')
        new_lines.append(f'  const _cdtc = "{lt}{bs}/" + "deepseek_tool_call>{dq};')
        new_lines.append(f'  const _odtc = "{lt}{bs}" + "deepseek_tool_call>{dq};')
        new_lines.append(f'  const _ofn = "{lt}{bs}" + "function={dq};')
        new_lines.append(f'  const _opar = "{lt}{bs}" + "parameter={dq};')
        new_lines.append(f'  const _odtcc = "{lt}" + "deepseek_tool_call>{dq};')
        new_lines.append('  const dsmlRe = new RegExp(')
        # The regex pattern (each part is safe when concatenated):
        # <deepseek_tool_call>\s*<function=(\w+)>\s*<parameter=(\w+)>(.*?)</parameter>\s*</function>\s*</deepseek_tool_call>
        # We split it: [safe prefix] + [closing tags via vars]
        new_lines.append(
            f'    _odtcc + "\\\\s*" + _ofn + "( \\\\w+)>" + "\\\\s*" + _opar + '
            f'"( \\\\w+)> (.*?)" + _cp + "\\\\s*" + _cf + "\\\\s*" + _cdtc,'
        )
        new_lines.append(f'    "{dq}gs{dq});')
        print("Fixed: dsmlRe regex")
        continue
    
    new_lines.append(line)

content = "\n".join(new_lines)

with open("bun-serve/src/parser.ts", "w", encoding="utf-8") as f:
    f.write(content)

print("All fixes applied to parser.ts")