<h1 align="center">AgriGym</h1>

<p align="center">
  <strong>Benchmarking Evidence-Grounded Tool-Use in Multimodal Agents for Agricultural Consultations</strong>
</p>

<p align="center">Boyu Luo · Yilun Liu · Yanran Tang · Ruihong Qiu · Zi Huang<br>The University of Queensland · Accepted to EACL 2027</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2611.36217v1"><strong>Paper</strong></a> ·
  <a href="https://wilfridluo.github.io/agri-gym/"><strong>Demo</strong></a> ·
  <a href="https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE"><strong>MIRAGE Dataset</strong></a> ·
  <a href="#main-results"><strong>Results</strong></a> ·
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="#citation"><strong>Citation</strong></a>
</p>

<p align="center">
  <a href="docs/assets/overview.png"><img src="docs/assets/overview.png" alt="AgriGym framework: a multimodal agent observes an agricultural case, calls tools to gather evidence, and submits a recommendation. A judge scores the recommendation and its trajectory." width="100%"></a>
</p>

AgriGym turns agricultural consultation questions into executable, multi-step episodes. A vision-language agent can inspect images, retrieve supporting cases, and query advisory tools before submitting a recommendation. The benchmark reports **answer quality** (0–4) and **process reliability** (0–6), with subscores for evidence grounding, trajectory quality, tool efficiency, and visual evidence use.

**Data source: [MIRAGE-MMST](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE).** The consultation questions, photographs, and expert reference answers originate from MIRAGE. AgriGym adds an executable environment, evidence tools, and trajectory-aware evaluation. We gratefully acknowledge the MIRAGE authors and the agricultural experts behind the source consultations. [MIRAGE project](https://mirage-benchmark.github.io/) · [MIRAGE paper](https://arxiv.org/abs/2506.20100)

## Demo

**[Open the trajectory explorer](https://wilfridluo.github.io/agri-gym/)**

Explore three saved Qwen3-VL-8B trajectories: tomato leaf spots, pantry moths and larvae, and a flower-identification case with an answer/process mismatch. The explorer includes original MIRAGE images, recorded crop/zoom outputs, tool feedback, evidence ledgers, final answers, expert references, and all five scoring dimensions. Saved local Qwen3-VL-8B judge scores are explicitly distinguished from the GPT-4o results in the main paper.

[![AgriGym showing an original MIRAGE consultation, recorded visual tool output, a tool timeline, and separate answer/process scores](docs/assets/demo-preview.png)](https://wilfridluo.github.io/agri-gym/)

The two published maple-gall and hazelnut-blight case summaries are also included. [Published case studies](https://arxiv.org/html/2611.36217v1#A1.SS1)

The demo runs entirely in the browser, with no model server or API key. For a local preview, run the following from the repository root and visit [localhost:8000](http://localhost:8000/). Source, provenance, and hosting instructions are in [`docs/`](docs/README.md).

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## Main results

The study evaluates ten vision-language agents under a shared tool set, step budget, and scoring rubric. Gemini 3.1 Flash-Lite achieves the highest overall score (**7.03/10**). Among open-weight agents, Qwen3-VL-8B-Instruct leads (**4.73/10**). [Experiments, §5](https://arxiv.org/html/2611.36217v1#S5)

<p align="center">
  <a href="docs/assets/main-results.png"><img src="docs/assets/main-results.png" alt="Paper Table 2 compares ten agents on answer quality, process reliability, process subscores, and average steps." width="900"></a>
</p>

For Qwen3-VL-8B-Instruct, **28% of adequate answers** still failed the process criterion. The diagnostic analysis uses thresholds of at least 3/4 for answer quality and 4/6 for process reliability. [Analysis, §5.5.1](https://arxiv.org/html/2611.36217v1#S5.SS5.SSS1)

<p align="center">
  <a href="docs/assets/process-failure.png"><img src="docs/assets/process-failure.png" alt="Paper Figure 4 shows the fraction of adequate answers whose process scores fall below threshold, ranging from 7% to 78% across agents." width="620"></a>
</p>

## Quick start

The public runner is [`run.py`](run.py). The following smoke run uses the MIRAGE-MMST test split and runs one trajectory with local vLLM. This smoke run does not require the paper’s external retrieval index or a judge API key. Use a CUDA environment compatible with [`requirement.txt`](requirement.txt).

```bash
git clone https://github.com/WilfridLuo/agri-gym.git
cd agri-gym
conda create -n agrigym python=3.12 -y
conda activate agrigym
python -m pip install -r requirement.txt

python run.py --help
python run.py --task eval --split test --mmst-subset MMST_Standard \
  --backend vllm --model-type qwen3 \
  --model-name Qwen/Qwen3-VL-2B-Instruct \
  --vllm-model-name Qwen/Qwen3-VL-2B-Instruct \
  --limit 1 --sample-mode sequential --batch-size 1 --concurrency 1 \
  --no-run-judge --no-preload-embedding
```

### Reproduce the benchmark

- **Dataset.** The runner loads `MMST_Standard` from [MIRAGE on Hugging Face](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE). Supply a prepared local split with `--mmst-json`.
- **Retrieval.** The paper uses an external AGMMU-based knowledge base, which this checkout does not ship. Provide its processed JSON with `--kb-processed-json` and the matching embedding index and manifest directory with `--kb-emb-dir`. Install `sentence-transformers` for embedding retrieval. Add `--kb-image-root` if the embedded image paths need a custom root.
- **Scoring.** Use `--run-judge --judge-backend api --judge-model-type openai --judge-model-name gpt-4o` with `OPENAI_API_KEY` in your environment to select the paper’s default judge. The [implementation appendix](https://arxiv.org/html/2611.36217v1#A1.SS10) describes the full evaluation setup.
- **Outputs.** Run artifacts are written under `mirage_mmst_output/`, or the path passed to `--output-dir`.

## Acknowledgments and data attribution

We thank **Vardhan Dongre, Chi Gui, Shubham Garg, Hooshang Nayyeri, Gokhan Tur, Dilek Hakkani-Tür, and Vikram S. Adve**, the authors of [MIRAGE](https://arxiv.org/abs/2506.20100), for releasing the source benchmark. We also acknowledge the agricultural experts and consultation contributors whose work underlies it.

AgriGym's consultation data comes from the `MMST_Standard` subset of [MIRAGE-Benchmark/MIRAGE on Hugging Face](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE). The dataset card lists **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**. The selected source images and reference excerpts in the demo retain that attribution; recorded visual tool outputs are derived from those images. See [demo asset credits](docs/assets/cases/ATTRIBUTION.md). Please cite MIRAGE alongside AgriGym when using these consultation data.

## Citation

```bibtex
@misc{luo2026agrigym,
  title         = {{AgriGym}: Benchmarking Evidence-Grounded Tool-Use in
                   Multimodal Agents for Agricultural Consultations},
  author        = {Luo, Boyu and Liu, Yilun and Tang, Yanran and Qiu, Ruihong and Huang, Zi},
  year          = {2026},
  eprint        = {2611.36217},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/pdf/2611.36217v1}
}
```

For the source consultation dataset:

```bibtex
@misc{dongre2025mirage,
  title         = {{MIRAGE}: A Benchmark for Multimodal Information-Seeking
                   and Reasoning in Agricultural Expert-Guided Conversations},
  author        = {Dongre, Vardhan and Gui, Chi and Garg, Shubham and
                   Nayyeri, Hooshang and Tur, Gokhan and
                   Hakkani-T{\"u}r, Dilek and Adve, Vikram S.},
  year          = {2025},
  eprint        = {2506.20100},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2506.20100}
}
```

Paper figures and case summaries are sourced from [arXiv v1](https://arxiv.org/html/2611.36217v1), which lists a CC BY 4.0 license.
