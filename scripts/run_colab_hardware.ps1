<#
.SYNOPSIS
Colab L4 GPU launcher for Track G Stage 3: Real Physical Hardware Digital-Twin Benchmark Suite
(Silverbox, Coupled Electric Drives, F-16 Ground Vibration Test, and EMPS).

.EXAMPLE
pwsh -File scripts/run_colab_hardware.ps1 -Mode l4 -Gpu L4 -Session pauli-ghost-hw -MaxMinutes 25 -StallMinutes 12 -Stop
#>
param(
    [string]$Gpu = "L4",
    [string]$Session = "pauli-ghost-hw",
    [ValidateSet("smoke", "l4")]
    [string]$Mode = "l4",
    [int]$MaxMinutes = 25,
    [int]$StallMinutes = 12,
    [string]$OutName = "real_hardware_benchmark_results.json",
    [switch]$Stop = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SafeSess = ($Session -replace '[^a-zA-Z0-9_-]', '_')
$Archive = Join-Path $env:TEMP "pauli_ghost_hw_${SafeSess}_${PID}_upload.tar.gz"
$RemoteScript = Join-Path $env:TEMP "pauli_ghost_hw_${SafeSess}_${PID}_remote.py"
$LocalResultsDir = Join-Path $RepoRoot "results"
$LocalFiguresDir = Join-Path $LocalResultsDir "figures"
New-Item -ItemType Directory -Force -Path $LocalResultsDir, $LocalFiguresDir | Out-Null

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "Step '$Step' failed with exit code $LASTEXITCODE." }
}

$RunDev = if ($Mode -eq "smoke") { "cpu" } else { "cuda" }
$InternalMaxMin = if ($Mode -eq "smoke") { 5 } else { [Math]::Max(5, $MaxMinutes - 4) }
$ExecArgs = @("exec", "-s", $Session, "--timeout", "0")
if ($env:HF_TOKEN) { $ExecArgs += @("--env", "HF_TOKEN=$($env:HF_TOKEN)") }
$ExecArgs += @("-f", $RemoteScript)

try {
    Write-Host "[1/4] Archiving pauli-ghost-tomography HEAD -> $Archive (Mode: $Mode, Out: $OutName)" -ForegroundColor Cyan
    git -C $RepoRoot archive --format=tar.gz -o $Archive HEAD
    Assert-Ok "git archive"

    $RemoteCode = @"
import importlib.util, os, signal, subprocess, sys, tarfile, threading, time

def run_live(cmd, env=None, stall_sec=0, max_sec=0):
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    t0 = time.monotonic()
    last = [t0, t0]
    done = threading.Event()
    killed = [None]
    def _stop():
        try:
            p.send_signal(signal.SIGABRT if hasattr(signal, "SIGABRT") and os.name != "nt" else signal.SIGTERM)
            p.wait(timeout=2.0)
        except Exception:
            try: p.kill()
            except Exception: pass
    def _watch():
        while not done.wait(15.0):
            now = time.monotonic()
            if max_sec > 0 and now - t0 >= max_sec:
                killed[0] = f"max runtime ({max_sec/60:.0f}m) exceeded"
                print(f"[WATCHDOG] {killed[0]} -> terminating", flush=True)
                _stop(); return
            if stall_sec > 0 and now - last[0] >= stall_sec:
                killed[0] = f"stalled for {stall_sec/60:.0f}m"
                print(f"[WATCHDOG] {killed[0]} -> terminating", flush=True)
                _stop(); return
            if now - last[1] >= 45.0:
                last[1] = now
                print(f"  [keepalive] elapsed={(now-t0)/60:.1f}m quiet={(now-last[0])/60:.1f}m", flush=True)
    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    try:
        for line in p.stdout:
            last[0] = last[1] = time.monotonic()
            print(line, end="", flush=True)
    finally:
        done.set(); th.join(timeout=2.0)
    rc = p.wait()
    if killed[0]: raise RuntimeError(f"Watchdog terminated: {killed[0]}")
    if rc != 0: raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")

os.makedirs("/content/pauli-ghost-tomography", exist_ok=True)
with tarfile.open("/content/pauli_ghost_hw.tar.gz", "r:gz") as tf:
    tf.extractall("/content/pauli-ghost-tomography", filter="data")
os.chdir("/content/pauli-ghost-tomography")
os.makedirs("/content/pauli-ghost-tomography/results/figures", exist_ok=True)

run_live(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
run_live([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])
for mod_name, pip_name in [("nonlinear_benchmarks", "nonlinear-benchmarks"), ("matplotlib", "matplotlib"), ("scipy", "scipy")]:
    if importlib.util.find_spec(mod_name) is None:
        run_live([sys.executable, "-m", "pip", "install", "-q", pip_name])

base_env = dict(
    os.environ,
    PYTHONUNBUFFERED="1",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
)

# Pre-flight strictly offline CPU-only hardware smoke test (test_hardware_smoke asserts 0 warnings internally!)
smoke_env = dict(base_env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
run_live([sys.executable, "-u", "-W", "always", "tests/test_hardware_smoke.py"], env=smoke_env, stall_sec=180, max_sec=180)

# Main Real Physical Hardware Digital-Twin Benchmark Suite (ZERO synthetic fallback in --mode l4!)
out_json = "/content/pauli-ghost-tomography/results/$OutName"
run_cmd = [
    sys.executable, "-X", "faulthandler", "-u", "experiments/run_real_hardware_benchmark.py",
    "--mode", "$Mode", "--device", "$RunDev", "--max-minutes", "$InternalMaxMin",
    "--out", out_json,
]
run_live(run_cmd, env=base_env, stall_sec=max(0, int($StallMinutes)) * 60, max_sec=max(0, int($MaxMinutes)) * 60)

# Generate publication figures from real hardware results and sync to paper/figures
run_live([
    sys.executable, "-u", "scripts/generate_hardware_figures.py",
    "--results", out_json,
    "--out-dir", "/content/pauli-ghost-tomography/results/figures",
    "--paper-figures-dir", "/content/pauli-ghost-tomography/paper/figures",
], env=base_env, stall_sec=180, max_sec=180)
"@
    [System.IO.File]::WriteAllText($RemoteScript, $RemoteCode, (New-Object System.Text.UTF8Encoding($false)))

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $statusOut = (colab status -s $Session 2>&1 | Out-String)
    $statusRc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    $hasSession = ($statusRc -eq 0) -and ($statusOut -match "Status:") -and ($statusOut -notmatch "not found")

    if ($hasSession) {
        Write-Host "[2/4] Reusing Colab session '$Session'" -ForegroundColor Green
    } else {
        Write-Host "[2/4] Provisioning Colab $Gpu session '$Session'..." -ForegroundColor Cyan
        colab new -s $Session --gpu $Gpu
        Assert-Ok "colab new"
    }

    Write-Host "[3/4] Uploading archive & running hardware pre-flight + Real-Hardware Suite ($Mode)..." -ForegroundColor Cyan
    colab upload -s $Session $Archive /content/pauli_ghost_hw.tar.gz
    Assert-Ok "colab upload"
    $execFailed = $false
    colab @ExecArgs
    $ExecArgs = $null
    if ($LASTEXITCODE -ne 0) {
        $execFailed = $true
        Write-Host "[WARN] colab exec failed ($LASTEXITCODE); attempting partial results download..." -ForegroundColor Yellow
    }

    $LocalOut = Join-Path $LocalResultsDir $OutName
    Write-Host "[4/4] Downloading /content/pauli-ghost-tomography/results/$OutName -> $LocalOut" -ForegroundColor Cyan
    colab download -s $Session "/content/pauli-ghost-tomography/results/$OutName" $LocalOut
    $dlRc = $LASTEXITCODE

    if (-not $execFailed -and $dlRc -eq 0) {
        $LocalPaperFigsDir = Join-Path $RepoRoot "paper\figures"
        New-Item -ItemType Directory -Force -Path $LocalPaperFigsDir | Out-Null
        foreach ($figName in @(
            "real_hardware_summary.png",
            "real_hardware_summary.pdf",
            "f16_blind_wingtip_reconstruction.png",
            "f16_blind_wingtip_reconstruction.pdf"
        )) {
            $prevFig = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            $dstFig = Join-Path $LocalFiguresDir $figName
            colab download -s $Session "/content/pauli-ghost-tomography/results/figures/$figName" $dstFig 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0 -and (Test-Path $dstFig)) {
                Copy-Item -Force $dstFig (Join-Path $LocalPaperFigsDir $figName)
            }
            $ErrorActionPreference = $prevFig
        }
    }

    if ($execFailed) { throw "colab exec failed (partial results attempted -> $LocalOut)." }
    if ($dlRc -ne 0) { throw "colab download failed with exit code $dlRc." }
    Write-Host "Done! Results saved to: $LocalOut" -ForegroundColor Green
} finally {
    if ($Stop) {
        Write-Host "Stopping Colab session '$Session'..." -ForegroundColor Yellow
        $prevStop = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        colab stop -s $Session 2>&1 | Out-Host
        $ErrorActionPreference = $prevStop
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $RemoteScript, $Archive
}
