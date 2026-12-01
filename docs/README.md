# AgriGym showcase

Static, browser-only replay of saved agent/environment interactions. No API key, model server, or JavaScript build step is required to serve the page. Fonts and the small Lucide icon bundle are self-hosted.

## Preview

From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open <http://localhost:8000/>. An HTTP server is needed to load `data/trajectories.json`.

## Records and provenance

The replay contains three recorded Qwen3-VL-8B agent trajectories evaluated by a local Qwen3-VL-8B judge. The original MIRAGE task IDs are `#475553`, `#813290`, and `#767839`. Every replay step comes from a saved `core_trajectory`; step scores and final scores are preserved. Display titles, short questions, case observations, and concise feedback descriptions are editorial summaries, rather than extra agent or judge output. The expandable record exposes the saved action parameters, rationale, feedback, and evidence ledger.

The input images and expert references come from [MIRAGE-MMST](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE), `MMST_Standard`, test split. Crop and zoom images are copied from the recorded tool artifacts without reconstruction. The JSON includes a SHA-256 manifest of these files. No model calls occur during replay.

Each step is presented in three phases: agent deliberation, action dispatch, and returned observation. The crop overlay follows the recorded crop or zoom parameters; the returned images are the original saved artifacts. Animation timing is illustrative (7.2 seconds per step at 1x), not measured inference latency. There are no synthetic tool results or live model calls. Automatic playback stops after one episode, pauses when the tab is hidden, and is off by default for visitors who prefer reduced motion.

The scene shows the first sentence of the saved answer as a labeled excerpt. The full answer and evaluation are expanded at the final step and remain available for manual inspection. Local-judge replay scores must not be substituted for the paper's GPT-4o benchmark scores. The repository README remains separate and does not promote the demo.

Data and asset attribution: [MIRAGE credits](assets/cases/ATTRIBUTION.md).

## Re-export

With the local MIRAGE Arrow cache and saved judge results available:

```bash
python scripts/export_showcase.py \
  --judge-results /path/to/judge_eval.jsonl \
  --dataset-cache /path/to/MIRAGE-Benchmark___mirage/MMST_Standard \
  --output-dir docs
```

This needs `pyarrow` and preserves the selected image bytes.

## Browser checks

With Node.js 20+ and Playwright installed, start the preview server, then run:

```bash
DEMO_URL=http://127.0.0.1:8000/ node scripts/test_showcase.cjs
```

Use `PLAYWRIGHT_MODULE` for a separately installed Playwright package and `CHROME_PATH` for an existing Chrome executable. The check covers all three cases and 15 steps, seven viewport widths, automatic playback, image switching, dialog pause/resume, seeking, deep links, keyboard tabs, network failure/retry, and reduced motion. It refreshes the demo screenshot in `assets/demo-preview.png`.

## Visual assets

The interface uses [Nunito](https://github.com/google/fonts/tree/main/ofl/nunito) under the [SIL Open Font License](assets/Nunito-OFL.txt), and [Lucide 0.468.0](https://lucide.dev/) under the [ISC license](assets/Lucide-LICENSE.txt). Both are bundled locally. The Lucide source list is `assets/icons-source.js`; to rebuild it with `lucide@0.468.0` and `esbuild` installed:

```bash
npx esbuild docs/assets/icons-source.js --bundle --minify --format=iife \
  --outfile=docs/assets/icons.js
```

## GitHub Pages

The repository includes a Pages deployment workflow. In the repository settings, select **Pages > Build and deployment > Source > GitHub Actions**. Run **Deploy AgriGym demo** from the Actions tab after initial enablement. Later changes on `main` redeploy automatically.

The expected project URL is <https://wilfridluo.github.io/agri-gym/>. Repository administrator access is required to enable Pages the first time.
