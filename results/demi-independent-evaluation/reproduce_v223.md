# Reproduce the independent v22.3 evaluation

Run these PowerShell commands from the repository root. They use the active local authentication for `oparaugunna`, the fetched Git revisions, and the contestant bundle in Downloads. The laptop stages files and summarizes results. Modal runs the simulations and inference.

## Stage and screen in the first console

```powershell
$evaluationDir = Join-Path (Get-Location) 'results\demi-independent-evaluation'
$contestantPack = Join-Path $env:USERPROFILE 'Downloads\reality-check-contestant-pack.zip'
$v223Json = Join-Path $evaluationDir 'person_b_v223_results.json'

py -3.11 (Join-Path $evaluationDir 'prepare_v223.py') --repo . --pack $contestantPack
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }

$env:MODAL_PROFILE = 'oparaugunna'
Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
$env:DEMI_V223_GPU = 'H100'
$env:PYTHONIOENCODING = 'utf-8'
$profile = py -m modal profile current
if ($LASTEXITCODE -ne 0 -or "$profile".Trim() -ne 'oparaugunna') {
    throw 'Expected the personal Modal profile oparaugunna'
}

py -m modal run --env main (Join-Path $evaluationDir 'modal_v223.py') --out $v223Json --phase screen --batch 4
```

H100 is the fallback for the observed L4 capacity queue. Keep every paired arm on the same GPU class and precision settings. To run another GPU class supported by the wrapper, use a separate output JSON and evaluate all comparison arms on that class. The wrapper checks metadata before resuming and saves each completed worker block. Re-run the screen command with the same configuration to resume eligible unfinished episodes.

## Update the summary in a second console

The watcher reads both checkpoints as they appear and refreshes `person_b_v223_summary.md`. Each Modal command writes its own JSON, so screening and confirmation can overlap.

```powershell
$evaluationDir = Join-Path (Get-Location) 'results\demi-independent-evaluation'
$confirm = Join-Path ([IO.Path]::GetTempPath()) 'demi-v223-person-b\confirmation.json'
py -3.14 -B (Join-Path $evaluationDir 'watch_v223.py') --confirmation $confirm --watch
```

## Create the selection and run confirmation in a third console

Once each task has at least four common compatible seeds across A, C, and D, create the confirmation checkpoint before viewing reserved results. The recorded selection was D based on all 64 matched screening pairs per candidate. Confirmation compares A and D on seeds 9100–9115. Each batch schedules `mock_m24_hole_decoy`, `bolt_and_nut_to_fixture`, and `mock_bolt_on_washer` first.

```powershell
$evaluationDir = Join-Path (Get-Location) 'results\demi-independent-evaluation'
$confirm = Join-Path ([IO.Path]::GetTempPath()) 'demi-v223-person-b\confirmation.json'
py -3.14 -B (Join-Path $evaluationDir 'watch_v223.py') --create-provisional $confirm
if ($LASTEXITCODE -ne 0) { throw 'Selection checkpoint was not created' }
$candidateArm = (Get-Content -Raw -Encoding UTF8 -LiteralPath $confirm | ConvertFrom-Json).selection.candidate
if ($candidateArm -notin @('C', 'D')) { throw 'The screen did not select a candidate' }

$env:MODAL_PROFILE = 'oparaugunna'
Remove-Item Env:MODAL_TOKEN_ID, Env:MODAL_TOKEN_SECRET -ErrorAction SilentlyContinue
$env:DEMI_V223_GPU = 'H100'
$env:PYTHONIOENCODING = 'utf-8'
$profile = py -m modal profile current
if ($LASTEXITCODE -ne 0 -or "$profile".Trim() -ne 'oparaugunna') {
    throw 'Expected the personal Modal profile oparaugunna'
}
py -m modal run --env main (Join-Path $evaluationDir 'modal_v223.py') --out $confirm --phase confirmation --candidate $candidateArm --batch 4
```

Run checkpoint creation once. To resume confirmation, read the existing selection and run the Modal confirmation command against the same checkpoint.

## Finalize the combined results

Wait for both Modal writers to exit. Use Ctrl+C in the watcher console to stop the watcher. For a detached watcher, identify the process by its `watch_v223.py` command line and `--watch` flag, then stop that process only. Finalization merges the checkpoints into `person_b_v223_results.json` and refreshes `person_b_v223_summary.md`.

```powershell
$evaluationDir = Join-Path (Get-Location) 'results\demi-independent-evaluation'
$confirm = Join-Path ([IO.Path]::GetTempPath()) 'demi-v223-person-b\confirmation.json'
py -3.14 -B (Join-Path $evaluationDir 'watch_v223.py') --confirmation $confirm --finalize
```

To regenerate the Markdown from the finalized JSON, run this command.

```powershell
$v223Json = Join-Path $evaluationDir 'person_b_v223_results.json'
$v223Summary = Join-Path $evaluationDir 'person_b_v223_summary.md'
py -3.11 (Join-Path $evaluationDir 'summarize_v223.py') $v223Json --output $v223Summary
```

## Evaluation-only changes

- `prepare_v223.py` stages separate temporary detached clones at policy `ab7b0306e385c6bed990dbf2ae44159b96706557` and harness `c6012d0756bb3b9195fb6d65c7e333869eae689b`. It verifies each checkout and records hashes of the staged policy, harness, engine, suite, and bundle. The team branch refs and checked-out v17.1 work stay intact. The default staging path is `%TEMP%\demi-v223-person-b`.
- The staged submission manifest points to `v223_cuda_override:Policy`. The override checks the loaded `assembly.py` hash, delegates to v22.3, and requests the same CUDA scene model across arms. It records actual CUDA placement and parameter dtypes for all inference towers. The wrapper checks GPU identity, BF16 support, native NVIDIA EGL rendering, and FP32 fallbacks. Scene pose inference uses CUDA FP32. The inventory and held towers use CUDA BF16 autocast with FP32 parameters. MuJoCo physics uses worker CPUs.
- `modal_v223.py` calls the pinned team HTTP evaluator and temporarily wraps its policy environment for the common flags and one arm's settings. A uses v22.3 defaults, C adds `ZS_STAND_SLOW=1`, and D sets `ZS_PERC_HELD_SETTLE=6`. Every arm uses `ZS_CONTACT_SLOW=1` and `ZS_SEGMENT_STRAIGHTEN=1`. At the fast wrist setting the initial and post-straightening holds are 7 and 3 steps for A and C, and 10 and 6 for D. The initial four-step `J45_SETTLE` addition depends on the effective wrist cap. Each executed M16 segment also holds for `HELD_SETTLE`.
- The screen runs both public tasks and the six canonical `mock_*` definitions from the 12-entry pinned harness suite. Each task uses seeds 9000–9007. The wrapper keeps public and synthetic results separate. The contestant image and engine use default public variation, `RC_SAFETY_STOP=measure`, 1,200 steps, and a 90-second cumulative act budget. The worker uses ephemeral storage in `oparaugunna`. Model weights come from `Dyst0/zero-shot-rc-perception` at `4c3ec10da45221edd914dddee27243423cf53e50`.
