# Model Layout

This project expects runtime model files to live under `models/` as real files.
Do not commit large model binaries to Git.

Recommended layout:

```text
models/
  s2-pro-fp16/
    dual_ar.bin
    dual_ar_config.json
    dac.bin
    dac_config.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
  s2-pro-int8-w8a8-g256/
    dual_ar.bin
    dual_ar_config.json
    dac.bin
    dac_config.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
  s2-pro-int8-w8a8-g64/
    dual_ar.bin
    dual_ar_config.json
    dac.bin
    dac_config.json
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
```

The project no longer relies on symlinks. Copy the files into each model directory.

Suggested sources:

```text
checkpoints/s2-pro/dual_ar_fp16.bin         -> models/s2-pro-fp16/dual_ar.bin
checkpoints/s2-pro/dual_ar_int8*.bin        -> models/s2-pro-int8-*/dual_ar.bin
checkpoints/s2-pro/dac*.bin or codec output -> models/*/dac.bin
checkpoints/s2-pro/*tokenizer*.json         -> models/*/
checkpoints/s2-pro/special_tokens_map.json  -> models/*/
```

Quick checks:

```powershell
Test-Path models\s2-pro-fp16\dual_ar.bin
Test-Path models\s2-pro-fp16\dac.bin
Test-Path models\s2-pro-fp16\tokenizer.json
```

Why binaries are ignored:

- `dual_ar.bin` and `dac.bin` are large enough to break normal GitHub pushes.
- Runtime models are machine-local assets, not source code.
- Keeping them out of Git avoids slow clones and accidental RPC timeout failures.

Recommended workflow:

1. Keep original downloads and conversion outputs in `checkpoints/`.
2. Copy runtime files into `models/`.
3. Run `scripts/test_all.ps1 -NoBuild` or `scripts/test_all.sh`.
4. Commit code, configs, and tests only.
