# AgriGym showcase

Static, browser-only replay of saved agent trajectories. No API key, model server, or JavaScript build step is required.

## Preview

From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open <http://localhost:8000/>. An HTTP server is needed to load `data/trajectories.json`.

## Records and provenance

The explorer contains three recorded Qwen3-VL-8B agent trajectories evaluated by a local Qwen3-VL-8B judge. The original MIRAGE task IDs are `#475553`, `#813290`, and `#767839`. Every replay step comes from a saved `core_trajectory`; step scores and final scores are preserved. Display titles, short questions, and case observations are editorial summaries, rather than extra agent or judge output.

The input images and expert references come from [MIRAGE-MMST](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE), `MMST_Standard`, test split. Crop and zoom images are copied from the recorded tool artifacts without reconstruction. The JSON includes a SHA-256 manifest of these files. No model calls occur during replay.

The published maple and hazelnut summaries appear in a separate section with the scores reported in AgriGym Appendix A.1. The main benchmark table uses the paper's GPT-4o evaluation. Local-judge replay scores must not be substituted for those published results.

Data and asset attribution: [MIRAGE credits](assets/cases/ATTRIBUTION.md).

## Re-export

With the local MIRAGE Arrow cache and saved judge results available:

```bash
python scripts/export_showcase.py \
  --judge-results /path/to/judge_eval.jsonl \
  --dataset-cache /path/to/MIRAGE-Benchmark___mirage/MMST_Standard \
  --output-dir docs
```

This needs `pyarrow` and preserves the selected image bytes. The static demo itself has no third-party runtime dependencies.

## GitHub Pages

The repository includes a Pages deployment workflow. In the repository settings, select **Pages > Build and deployment > Source > GitHub Actions**. Run **Deploy AgriGym demo** from the Actions tab after initial enablement. Later changes on `main` redeploy automatically.

The expected project URL is <https://wilfridluo.github.io/agri-gym/>. Repository administrator access is required to enable Pages the first time.
