"""Export selected saved trajectories and their original images for the static demo."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote


CASES = {
    "475553": {
        "key": "tomato",
        "title": "Tomato leaf spots",
        "theme": "Visual inspection",
        "question_short": "Is this early blight, Septoria leaf spot, or damage from a neem-oil spray?",
        "note": "The recorded trajectory crops and magnifies a leaf before requesting diagnostic evidence. The final response and its saved judge scores are shown as recorded.",
    },
    "813290": {
        "key": "pantry",
        "title": "Pantry moths & larvae",
        "theme": "Retrieval & management",
        "question_short": "Are the moths and worm-like larvae in the pantry related, and how can the infestation be managed?",
        "note": "This run combines issue triage, knowledge-base search, management advice, and multimodal retrieval. The returned candidates include both relevant and mismatched species.",
    },
    "767839": {
        "key": "mallow",
        "title": "A flower, an evidence gap",
        "theme": "Answer / process mismatch",
        "question_short": "What is this tall, dark-pink flowering plant with five delicate petals?",
        "note": "The final species identification matches the reference, but the saved judge assigns a process score of zero. Inspect the returned species and the evidence ledger alongside the answer.",
    },
}


def scrub(value, paths):
    if isinstance(value, dict):
        return {
            key: scrub(item, paths)
            for key, item in value.items()
            if key != "embedding_instance_id"
        }
    if isinstance(value, list):
        return [scrub(item, paths) for item in value]
    if isinstance(value, str):
        if value in paths:
            return paths[value]
        if value.startswith(("/home/", "/data/", "/tmp/")):
            return Path(value).name
    return value


def load_records(source):
    records = {}
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            identifier = str(record.get("task_id", "")).lstrip("#")
            if identifier in CASES:
                if identifier in records:
                    raise ValueError(f"Duplicate showcase task: {identifier}")
                records[identifier] = record
    if set(records) != set(CASES):
        raise ValueError(f"Missing showcase tasks: {set(CASES) - set(records)}")
    return records


def load_images(cache):
    import pyarrow.ipc as ipc

    images = {}
    for source in sorted(cache.rglob("*test*.arrow")):
        with ipc.open_stream(str(source)) as reader:
            for batch in reader:
                identifiers = batch.column(batch.schema.get_field_index("id")).to_pylist()
                for index, identifier in enumerate(identifiers):
                    task_id = str(identifier).lstrip("#")
                    if task_id not in CASES:
                        continue
                    images[task_id] = []
                    for key in ("image_1", "image_2", "image_3"):
                        value = batch.column(batch.schema.get_field_index(key))[index].as_py()
                        if value and value.get("bytes"):
                            images[task_id].append((key, value["bytes"]))
    if set(images) != set(CASES) or not all(images.values()):
        raise ValueError("The cache must contain all selected MIRAGE-MMST images")
    return images


def image_suffix(content):
    if content.startswith(b"\x89PNG"):
        return ".png"
    if content.startswith(b"\xff\xd8"):
        return ".jpg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("Unsupported source image format")


def export(records, images, destination, source_name):
    asset_dir = destination / "assets" / "cases"
    asset_dir.mkdir(parents=True, exist_ok=True)
    asset_manifest = []
    episodes = []

    def save_asset(name, content, origin):
        output = asset_dir / name
        output.write_bytes(content)
        url = f"assets/cases/{name}"
        asset_manifest.append({
            "path": url,
            "origin": origin,
            "sha256": hashlib.sha256(content).hexdigest(),
        })
        return url

    for task_id, metadata in CASES.items():
        record = records[task_id]
        paths = {}
        originals = []
        for key, content in images[task_id]:
            url = save_asset(
                f"{task_id}-{key}{image_suffix(content)}", content,
                f"MIRAGE/MMST_Standard/test/#{task_id}/{key}",
            )
            originals.append(url)
            for original in record.get("image_paths", []):
                if unquote(original).endswith(f"/#{task_id}/{key}"):
                    paths[original] = url
        for artifact in record.get("visual_artifacts", []):
            original = Path(artifact["generated_image_path"])
            if not original.is_file():
                raise FileNotFoundError(original)
            url = save_asset(
                f"{task_id}-step-{artifact['step']}-{artifact['operation']}{original.suffix}",
                original.read_bytes(),
                f"Saved agent output, task #{task_id}, step {artifact['step']}",
            )
            paths[str(original)] = url
        judge = record["judge"]
        steps = []
        for step in record["core_trajectory"]["steps"]:
            artifact = step.get("visual_artifact") or {}
            steps.append(scrub({
                "step": step["step"],
                "action": step["action"],
                "params": step.get("params") or {},
                "reason": step.get("agent_reason") or {},
                "feedback": step.get("tool_feedback") or {},
                "ledger": step.get("tool_evidence_ledger") or {},
                "image": paths.get(artifact.get("generated_image_path")),
                "input_image": paths.get(artifact.get("source_image_path")),
                "step_score": (step.get("judge") or {}).get("score"),
            }, paths))
        episodes.append({
            **metadata,
            "task_id": f"#{task_id}",
            "dataset_index": record["dataset_index"],
            "category": record.get("metadata", {}).get("category"),
            "question": record["query"].split("User: ", 1)[-1].strip(),
            "reference": record["gt_answer"],
            "answer": record["final_answer"],
            "images": originals,
            "scores": {"answer": judge["answer_score"], "process": judge["process_score"], "total": judge["total_score"]},
            "subscores": judge["subscores"],
            "flags": judge.get("flags", []),
            "steps": steps,
        })
    payload = {
        "schema_version": "agrigym_showcase_v1",
        "dataset": "MIRAGE-Benchmark/MIRAGE",
        "subset": "MMST_Standard",
        "split": "test",
        "dataset_url": "https://huggingface.co/datasets/MIRAGE-Benchmark/MIRAGE",
        "dataset_license": "CC BY-SA 4.0",
        "agent": "Qwen/Qwen3-VL-8B-Instruct",
        "judge": "Qwen/Qwen3-VL-8B-Instruct",
        "source_file": source_name,
        "score_note": "Saved local-judge scores, not expert endorsements or the GPT-4o scores in the main results table.",
        "cases": episodes,
        "assets": asset_manifest,
    }
    data_dir = destination / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "trajectories.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(episodes)} trajectories and {len(asset_manifest)} source images to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-results", required=True, type=Path)
    parser.add_argument("--dataset-cache", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()
    export(load_records(args.judge_results), load_images(args.dataset_cache), args.output_dir, args.judge_results.name)


if __name__ == "__main__":
    main()
