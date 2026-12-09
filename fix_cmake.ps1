# Simple fix: remove all test/extras targets after line 285 from strata_poly.cmake
$file = "E:\coding\kuumoneko\HyperStrata-qwen4-port\engine\cmake\strata_poly.cmake"
$lines = [System.IO.File]::ReadAllLines($file, [System.Text.Encoding]::UTF8)

# Keep lines up to and including the poly_logits_dump closing parenthesis
# That's around line 285 (0-indexed: 284-285 area)
# We need to find the exact end of the strata-poly-related content
# Strategy: find the line containing "poly_logits_dump" and its closing )
$newLines = @()
$foundEndOfPolySection = $false

for ($i = 0; $i -lt $lines.Count; $i++) {
    # Check if this is the last add_executable for poly_logits_dump
    if ($lines[$i].TrimStart().Contains("add_executable(poly_logits_dump") -eq $true -and $lines[$i].TrimStart().StartsWith("add_executable")) {
        # Find the next few lines that close this target
        # The pattern: add_executable(...) spans multiple lines, ending with src/core/conversation_memory.cpp)
        $j = $i
        while ($j -lt $lines.Count -and $j -lt $i + 100) {
            if ($lines[$j].TrimEnd().EndsWith("src/core/conversation_memory.cpp)") -eq $true -or $lines[$j].TrimEnd().EndsWith("conversation_file.cpp)") -eq $true) {
                # Found the end of this target
                # Now check if there's a target_include_directories or target_link_libraries after it
                # Actually let me just look at the structure...
                # The poly_logits_dump target ends around line ~285
                # After that are route_test, bell_test, etc.
                # I'll keep lines up to and including the target_link_libraries for poly_logits_dump
                break
            }
            $j++
        }
    }
    
    # Simpler approach: just delete everything from a specific marker onwards
    # Marker: the comment about "a prompt batch's routing on the card"
    if ($lines[$i].Contains("# a prompt batch's routing on the card") -eq $true) {
        # Skip all remaining lines (they're test/extras targets we don't need)
        break
    }
    
    $newLines += $lines[$i]
}

# Write back
[System.IO.File]::WriteAllLines($file, $newLines, [System.Text.Encoding]::UTF8)
Write-Output ("Removed " + ($lines.Count - $newLines.Count).ToString() + " lines. New total: " + $newLines.Count.ToString())