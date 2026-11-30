# MIRAGE source credits

The consultation images, questions, and expert reference answers for tasks `#475553`, `#813290`, and `#767839` originate from:

- Dataset: [MIRAGE-Benchmark/MIRAGE](https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE), `MMST_Standard`, test split.
- Paper: [MIRAGE: A Benchmark for Multimodal Information-Seeking and Reasoning in Agricultural Expert-Guided Conversations](https://arxiv.org/abs/2506.20100).
- Authors: Vardhan Dongre, Chi Gui, Shubham Garg, Hooshang Nayyeri, Gokhan Tur, Dilek Hakkani-Tür, and Vikram S. Adve.
- Project: <https://mirage-benchmark.github.io/>.
- Dataset license: [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/), as listed on the dataset card.

We thank the MIRAGE authors, agricultural experts, and consultation contributors for making the source material available.

Files named `*-image_*` preserve the original cached image bytes. Files named `*-step-*` are crop/zoom derivatives produced by the saved AgriGym agent run. These source images and their image derivatives are shared under CC BY-SA 4.0. The adjacent JSON contains source identifiers and SHA-256 hashes.

AgriGym supplies the executable environment, tool calls, generated answers, and evaluation records. Its automated scores should not be read as MIRAGE author or agricultural expert endorsements. Short titles and descriptions are presentation summaries; full selected questions, references, and saved feedback are available in `../../data/trajectories.json`.
