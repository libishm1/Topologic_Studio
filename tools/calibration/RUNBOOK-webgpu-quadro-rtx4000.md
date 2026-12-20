# Running the 218-case WebGPU validation suite on a Quadro RTX 4000

This runbook reruns the WebGPU validation suite on an NVIDIA Quadro RTX 4000 so the GPU result can be compared with the Intel UHD 770 run. It is written so a person or a coding agent on the NVIDIA machine can follow it step by step.

Needs: Windows with Node 20 or newer, Git, Google Chrome and a current NVIDIA driver. About 2 hours. Keep the machine otherwise quiet and plugged in.

## 0. Preflight on the NVIDIA machine (10 min)

Stop and report if any check fails.

1. Sit at the machine, not over Remote Desktop. In RDP sessions Windows often renders with the Microsoft Basic Render Driver instead of the GPU, and the runner would refuse it or measure the wrong device.
2. Driver: install the current NVIDIA RTX Enterprise (Quadro) driver for the Quadro RTX 4000 from nvidia.com/drivers. The card is Turing (TU104, 8 GB), DirectX 12 feature level 12_1. Chrome's WebGPU on Windows runs on Direct3D 12, which this card supports. `nvidia-smi` must list the card.
3. Chrome: update to the current version, open chrome://gpu and check "WebGPU: Hardware accelerated" and that the listed GPU is the NVIDIA Quadro RTX 4000.
4. If the machine also has an integrated GPU: Windows Settings, System, Display, Graphics, set Chrome to High performance (the NVIDIA card). The runner also asks for the high-performance adapter.
5. Power plan High performance, sleep off, no other GPU work (games, renders, CUDA jobs) during the run.
6. If Chrome reports "device lost" during the run, note the case and report it. Do not change Windows TDR settings.

## 1. Get main (commit 566fe9f or later)

```
git clone https://github.com/libishm1/Topologic_Studio.git
cd Topologic_Studio
npm ci
cd topologicpy-web-frontend
npm ci
cd ..
git log --oneline -1
```

Write down the commit printed by the last line; it goes in the report.

## 2. Check that every case is supported (seconds)

```
node tools/calibration/validation-suite-gpu.mjs --snap holes --burner-vapour --dry-supported
```

It must print `218/218 supported`. If Chrome is installed somewhere unusual, add `--chrome "<path to chrome.exe>"` to this and the next command.

## 3. Run the suite (about 2 h)

```
node tools/calibration/validation-suite-gpu.mjs --snap holes --burner-vapour --json suite-webgpu-rtx4000.json --checkpoint suite-webgpu-rtx4000.jsonl --resume
```

The run is resumable: if it stops, run the same line again and it skips the cases already in the checkpoint.

The log line `WebGPU adapter:` must read vendor nvidia, architecture turing and `fallback=false`. If it names another adapter, or a software adapter, stop and report it. Never pass `--allow-software` for this run; that flag is for CI only and its results are not for calibration.

## 4. Bring the results back

Commit `suite-webgpu-rtx4000.json` and `suite-webgpu-rtx4000.jsonl` to the PR branch `docs/gpu-runbook-quadro` under `tools/calibration/results/` (gzip any file over 20 MB), and post a PR comment with:

- the commit from step 1;
- the chrome://gpu driver version line;
- the `WebGPU adapter:` log line;
- any cases that reported device lost or stopped.

Keep these result files on the PR branch only; they leave before the PR merges unless the owner decides otherwise.

## Pass rule (fixed before the run)

1. 218 of 218 runs healthy and 0 stopped.
2. The three calibrated quantities stay calibrated: hot-layer temperature and layer depth at 0.27 m and the ceiling jet at 0.34 m.
3. Their bias and spread stay within 0.05 of the Intel UHD 770 run. Before comparing, rescore the Intel run with the scorer at the same commit as the NVIDIA run, because the 2026-12-18 audit fixes changed the scorer (grid rule, dry O2 and CO2, missing devices). The Intel values under the old scorer were 0.964/0.225, 0.981/0.176 and 1.099/0.150; if rescoring changes them, compare against the rescored values.

If the rule passes, the claim becomes: calibrated on Intel and NVIDIA GPUs. If it fails, the claim stays at the Intel GPU only and the differences are reported as found.
