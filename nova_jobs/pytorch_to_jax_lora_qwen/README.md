## Nova OnDemand job for PyTorch -> JAX LoRA (Qwen2.5-Coder-7B)

Use this directory as a clean, self-contained job template for Job Composer.

### Files
- `job.sh`: Slurm script you can paste into Job Composer (or upload). Defaults to 1×A100, QLoRA, short sanity run.

### How to use in Job Composer
1) In Nova OnDemand, click **New Job → From Default Template**.
2) In the job file explorer, replace the generated `job.sh` with the contents of this `job.sh` (copy/paste), or upload this file.
3) Adjust if needed:
   - `--partition` and `--gres=gpu:` if you want more GPUs.
   - Remove `--max-train-samples 200` for a full run.
   - Point the conda/venv activation lines to your env.
4) Submit and monitor the output (`pt2jax-<jobid>.out`).

### Notes
- Base model: `Qwen/Qwen2.5-Coder-7B-Instruct` (Apache 2.0, good at code, no gating). Change `--base-model` if you prefer another.
- Caches: set to `$SCRATCH` to avoid home quota pressure.
- Script calls the training code at `fine-tuning/pytorch_to_jax_lora/train.py` in this repo.
