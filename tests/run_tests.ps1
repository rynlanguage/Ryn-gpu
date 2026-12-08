# Runs the ryn-gpu test programs on the local Vulkan device and checks their output.
# Requires `ryn` on PATH and a Vulkan driver with a compute queue.
param([switch]$Validation)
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

# 0. Unit tests (CPU-only, no Vulkan device required).
foreach ($unit in @("src\spirv.ryn", "src\memory.ryn")) {
    $uout = & ryn test (Join-Path $root $unit) 2>&1 | Out-String
    Check "ryn test $unit" ($LASTEXITCODE -eq 0 -and $uout -match "0 failed") "exit=$LASTEXITCODE out=$uout"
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

# 2c. One batch with copies and dependent dispatches: correct only if the barriers work
#     (tests/batch_chain/src/main.ryn; removing the barriers gives mismatches=1000).
$r = Invoke-Ryn (Join-Path $root "tests\batch_chain")
Check "batch_chain barriers order copies and dispatches" ($r.Code -eq 0 -and $r.Out -match "mismatches=0") "exit=$($r.Code) out=$($r.Out)"

# 2d. Optional: the same programs under the Khronos validation layer. Off by default, because the
#     NVIDIA Optimus layer that the loader adds first crashes the instance (see README); it is disabled
#     for these runs. Enable with: powershell -File tests\run_tests.ps1 -Validation
if ($Validation) {
    $env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
    $env:DISABLE_LAYER_NV_OPTIMUS_1 = "1"
    try {
        foreach ($dir in @("examples\hello_gpu", "tests\release_loop", "tests\pool_checks", "tests\batch_chain", "tests\codegen_check", "tests\reduce_check", "tests\barrier_check", "tests\float_check", "tests\compile_check", "tests\tensor_check")) {
            $r = Invoke-Ryn (Join-Path $root $dir)
            Check "validation clean: $dir" ($r.Code -eq 0 -and $r.Out -notmatch "Validation (Error|Warning)") "exit=$($r.Code) out=$($r.Out)"
        }
    } finally {
        $env:VK_INSTANCE_LAYERS = $null
        $env:DISABLE_LAYER_NV_OPTIMUS_1 = $null
    }
}
# 2e. Kernels generated in Ryn (src/spirv.ryn, src/kernels.ryn): add_one synchronous, scale_add over three
#     buffers in a batch. Both must give the exact expected values.
$r = Invoke-Ryn (Join-Path $root "tests\codegen_check")
Check "codegen_check: Ryn-generated kernels compute exact results" ($r.Code -eq 0 -and $r.Out -match "add_one mismatches=0 scale_add mismatches=0") "exit=$($r.Code) out=$($r.Out)"
# 2f. Workgroup reduction generated in Ryn: shared memory, barrier, loop over the tree steps.
$r = Invoke-Ryn (Join-Path $root "tests\reduce_check")
Check "reduce_check: workgroup sums are exact" ($r.Code -eq 0 -and $r.Out -match "mismatches=0") "exit=$($r.Code) out=$($r.Out)"

# 2g. Barrier check: every element reads its mirror lane's value written by another warp. Runs with a delay
#     for the upper warp, so a missing barrier fails reliably (verified: 1800-2300 mismatches without it).
$r = Invoke-Ryn (Join-Path $root "tests\barrier_check")
Check "barrier_check: barrier orders workgroup memory across warps" ($r.Code -eq 0 -and $r.Out -match "mismatches=0") "exit=$($r.Code) out=$($r.Out)"
# 2h. f32 kernel generated in Ryn (saxpy: 2.5 * x + y), exact equality on every element.
$r = Invoke-Ryn (Join-Path $root "tests\float_check")
Check "float_check: f32 kernel computes exact results" ($r.Code -eq 0 -and $r.Out -match "mismatches=0") "exit=$($r.Code) out=$($r.Out)"
# 2i. The compiler: kernels/*.rk (Ryn subset) compiled to SPIR-V and run; bad sources must be rejected with the line.
$r = Invoke-Ryn (Join-Path $root "tests\compile_check")
Check "compile_check: compiled kernels exact, bad sources rejected" ($r.Code -eq 0 -and $r.Out -match "add_one mismatches=0 saxpy mismatches=0 reduce mismatches=0" -and $r.Out -match "5 of 5|with the right line: 5") "exit=$($r.Code) out=$($r.Out)"
# 2j. Stage 8 tensor kernels (prefix_sum.rk, reduce_f32.rk with shared f32, matmul.rk) + SHA-256 KernelCache.
$r = Invoke-Ryn (Join-Path $root "tests\tensor_check")
Check "tensor_check: prefix_sum, reduce_f32, matmul exact, SHA-256 cache works" ($r.Code -eq 0 -and $r.Out -match "prefix_sum mismatches=0 reduce_f32 mismatches=0 matmul mismatches=0 disk_freelist_bad=0 cache_hits=3 cache_misses=3") "exit=$($r.Code) out=$($r.Out)"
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