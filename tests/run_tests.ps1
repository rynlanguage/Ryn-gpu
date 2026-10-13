# Runs the ryn-gpu test programs on the local Vulkan device and checks their output.
# Requires `ryn` on PATH and a Vulkan driver with a compute queue.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$failures = 0

function Invoke-Ryn([string]$dir) {
    Push-Location $dir
    try {
        $out = & ryn run . 2>&1 | Out-String
        return @{ Code = $LASTEXITCODE; Out = $out }
    } finally { Pop-Location }
}

function Check([string]$name, [bool]$ok, [string]$detail) {
    if ($ok) { Write-Output "PASS  $name" }
    else { Write-Output "FAIL  $name :: $detail"; $script:failures++ }
}

# 1. The end-to-end example: every value must be computed correctly.
$r = Invoke-Ryn (Join-Path $root "examples\hello_gpu")
Check "hello_gpu computes all values" ($r.Code -eq 0 -and $r.Out -match "mismatches=0") "exit=$($r.Code) out=$($r.Out)"
Check "hello_gpu releases every object" ($r.Out -notmatch "not released") "out=$($r.Out)"

# 2. Resource release: repeated open / allocate / run / release must keep working.
$r = Invoke-Ryn (Join-Path $root "tests\release_loop")
Check "release_loop 40 rounds" ($r.Code -eq 0 -and $r.Out -match "failed_rounds=0") "exit=$($r.Code) out=$($r.Out)"
Check "release_loop releases every object" ($r.Out -notmatch "not released") "out=$($r.Out)"

# 2b. Pool and object counter checks (see tests/pool_checks/src/main.ryn).
$r = Invoke-Ryn (Join-Path $root "tests\pool_checks")
Check "pool_checks all pass" ($r.Code -eq 0 -and $r.Out -match "failures=0") "exit=$($r.Code) out=$($r.Out)"

# 3. Negative control: with a wrong expected formula every value must mismatch, so the check above
#    cannot pass by accident (the kernel really runs and writes the data).
$neg = Join-Path $env:TEMP "rgpu_negative_control"
New-Item -ItemType Directory -Force "$neg\src" | Out-Null
Copy-Item (Join-Path $root "examples\hello_gpu\ryn.yaml") $neg -Force
$yaml = [IO.File]::ReadAllText("$neg\ryn.yaml").Replace("path: ../..", "path: " + $root.Replace('\', '/'))
[IO.File]::WriteAllText("$neg\ryn.yaml", $yaml, [Text.UTF8Encoding]::new($false))
$main = [IO.File]::ReadAllText((Join-Path $root "examples\hello_gpu\src\main.ryn")).Replace("(2 * j + 1) as u32", "(2 * j + 2) as u32")
[IO.File]::WriteAllText("$neg\src\main.ryn", $main, [Text.UTF8Encoding]::new($false))
$r = Invoke-Ryn $neg
Check "negative control mismatches all 1000" ($r.Out -match "elements=1000 mismatches=1000") "exit=$($r.Code) out=$($r.Out)"

Write-Output ""
if ($failures -eq 0) { Write-Output "all tests passed" } else { Write-Output "$failures test(s) failed"; exit 1 }