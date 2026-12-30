<#
.SYNOPSIS
Colab L4 GPU launcher for Track G Stage 2: Real 3D MuJoCo Occluded Coupled-Body Video Benchmark
+ Full Off-Resonance Detuning Phase Diagram.

.EXAMPLE
pwsh -File scripts/run_colab_mujoco.ps1 -Mode l4 -Gpu L4 -Session pauli-ghost-mujoco -MaxMinutes 25 -Stop
#>
param(
    [string]$Gpu = "L4",
    [string]$Session = "pauli-ghost-mujoco",
    [ValidateSet("smoke", "l4")]
    [string]$Mode = "l4",
    [int]$MaxMinutes = 25,
    [int]$StallMinutes = 12,
    [string]$OutName = "mujoco_and_sweep_results.json",
    [switch]$OnlyMuJoCoSweep = $false,
    [switch]$Stop = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SafeSess = ($Session -replace '[^a-zA-Z0-9_-]', '_')
$Archive = Join-Path $env:TEMP "pauli_ghost_mj_${SafeSess}_${PID}_upload.tar.gz"
$RemoteScript = Join-Path $env:TEMP "pauli_ghost_mj_${SafeSess}_${PID}_remote.py"
$LocalResultsDir = Join-Path $RepoRoot "results"
$LocalFiguresDir = Join-Path $LocalResultsDir "figures"
New-Item -ItemType Directory -Force -Path $LocalResultsDir, $LocalFiguresDir | Out-Null

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "Step '$Step' failed with exit code $LASTEXITCODE." }
}

$LocalOut = Join-Path $LocalResultsDir $OutName
if ($OnlyMuJoCoSweep -and -not (Test-Path $LocalOut)) {
    throw "-OnlyMuJoCoSweep requires existing results file at '$LocalOut' to merge into."
}
$RunDev = if ($Mode -eq "smoke") { "cpu" } else { "cuda" }
$InternalMaxMin = if ($Mode -eq "smoke") { 5 } else { [Math]::Max(5, $MaxMinutes - 5) }
$OnlySweepFlag = if ($OnlyMuJoCoSweep) { "True" } else { "False" }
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

def probe_mujoco_gl(backend):
    probe_env = dict(os.environ, MUJOCO_GL=backend)
    code = (
        "import mujoco; "
        "m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>'); "
        "d = mujoco.MjData(m); r = mujoco.Renderer(m, height=64, width=64); r.update_scene(d); r.render(); r.close(); "
        "print('MUJOCO_GL_OK:', '" + backend + "')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=probe_env, capture_output=True, text=True)
    if res.returncode == 0:
        print(res.stdout.strip(), flush=True)
        return True
    print(f"[INFO] MUJOCO_GL={backend} probe failed: {(res.stderr or res.stdout).strip()[:240]}", flush=True)
    return False

os.makedirs("/content/pauli-ghost-tomography", exist_ok=True)
with tarfile.open("/content/pauli_ghost_mujoco.tar.gz", "r:gz") as tf:
    tf.extractall("/content/pauli-ghost-tomography", filter="data")
os.chdir("/content/pauli-ghost-tomography")
os.makedirs("/content/pauli-ghost-tomography/results/figures", exist_ok=True)

run_live(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
run_live([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])
for pkg in ("mujoco", "transformers", "matplotlib", "PIL"):
    pip_name = "pillow" if pkg == "PIL" else pkg
    if importlib.util.find_spec(pkg) is None:
        run_live([sys.executable, "-m", "pip", "install", "-q", pip_name])

# Select MuJoCo headless OpenGL backend: prefer EGL on L4 GPU, fall back to OSMesa cleanly
gl_backend = "egl"
if not probe_mujoco_gl("egl"):
    if not probe_mujoco_gl("osmesa"):
        run_live(["apt-get", "-qq", "update"])
        run_live(["apt-get", "-qq", "install", "-y", "libosmesa6-dev", "libgl1-mesa-glx", "libglfw3"])
        if not probe_mujoco_gl("osmesa"):
            raise RuntimeError("Neither MUJOCO_GL=egl nor MUJOCO_GL=osmesa succeeded on this Colab host.")
    gl_backend = "osmesa"
print(f"[MUJOCO] Selected headless backend: MUJOCO_GL={gl_backend}", flush=True)

base_env = dict(
    os.environ,
    PYTHONUNBUFFERED="1",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    MUJOCO_GL=gl_backend,
)

# Pre-flight CPU-only MuJoCo smoke test (strictly offline & CPU-only!)
smoke_env = dict(base_env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
if gl_backend == "egl":
    # Under CUDA_VISIBLE_DEVICES="", EGL may require osmesa fallback if GPU EGL device is hidden
    smoke_probe = subprocess.run(
        [sys.executable, "-c", "import mujoco; m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>'); d=mujoco.MjData(m); r=mujoco.Renderer(m,32,32); r.update_scene(d); r.render(); r.close()"],
        env=smoke_env, capture_output=True, text=True
    )
    if smoke_probe.returncode != 0:
        if probe_mujoco_gl("osmesa"):
            smoke_env["MUJOCO_GL"] = "osmesa"
run_live([sys.executable, "-u", "-W", "always", "tests/test_mujoco_smoke.py"], env=smoke_env, stall_sec=180, max_sec=180)

# Main Stage 2 benchmark + full off-resonance detuning sweep
out_json = "/content/pauli-ghost-tomography/results/$OutName"
run_cmd = [
    sys.executable, "-X", "faulthandler", "-u", "experiments/run_mujoco_and_sweep.py",
    "--mode", "$Mode", "--device", "$RunDev", "--max-minutes", "$InternalMaxMin",
    "--out", out_json,
]
if ${OnlySweepFlag}:
    run_cmd.extend(["--only-mujoco-sweep", "--merge-into", "/content/pauli_ghost_base_results.json"])
run_live(run_cmd, env=base_env, stall_sec=max(0, int($StallMinutes)) * 60, max_sec=max(0, int($MaxMinutes)) * 60)

# Generate publication figures matching the L4 results (and sync to paper/figures)
run_live([
    sys.executable, "-u", "scripts/generate_stage2_figures.py",
    "--results", out_json, "--out-dir", "/content/pauli-ghost-tomography/results/figures",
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

    Write-Host "[3/4] Uploading archive & running MuJoCo pre-flight + Stage 2 ($Mode)..." -ForegroundColor Cyan
    colab upload -s $Session $Archive /content/pauli_ghost_mujoco.tar.gz
    Assert-Ok "colab upload"
    if ($OnlyMuJoCoSweep) {
        Write-Host "  Uploading base Stage 2 JSON ($LocalOut) -> /content/pauli_ghost_base_results.json" -ForegroundColor Cyan
        colab upload -s $Session $LocalOut /content/pauli_ghost_base_results.json
        Assert-Ok "colab upload base json"
    }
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
            "mujoco_occluded_views.png",
            "detuning_phase_diagram.png",
            "detuning_phase_diagram.pdf",
            "mujoco_dark_reconstruction.png",
            "mujoco_dark_reconstruction.pdf"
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
