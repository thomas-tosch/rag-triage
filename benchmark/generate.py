"""Run or resume the locally frozen generation study from a prepared checkout."""

import argparse
import json
import time
from pathlib import Path

from .dataset import ROOT, checksum, digest, read, save, verify
from .local import FLAGS, SETTINGS, MODELS, serve
from .runner import load
from .study import freeze, rank, prompt_for, treatments

PINS = {
    "development": "8e2880f40dd4de6f886b807c70622dd4a0c8ae1238f9ba871fb5690d08e441f9",
    "confirmation": "9dbc280f462e5164007af525dc8f1176e2f2197cdb213ff1d27fe173704b0d92",
}


def load_questions(root: Path, stage: str) -> list[dict]:
    split = "confirmation" if stage == "confirmation" else "development"
    path = root / f"{split}.json"
    verify(path, PINS[split])
    return read(path)


def model_config(size: str) -> dict:
    return dict(sha=MODELS[size][1], flags=FLAGS, settings=SETTINGS)


def tasks(stage, questions, corpus, ranks, config):
    # Identical prompts share a completion only within the same model configuration.
    context = digest(json.dumps(config, sort_keys=True))
    limit = {"smoke": 6, "large": 12}.get(stage, len(questions))
    extra_count = {"development": 12, "confirmation": 50}.get(stage, 0)
    if ranks is None:
        ranks = [None] * len(questions)
    for i, (q, ranking) in enumerate(zip(questions, ranks, strict=True)):
        if i >= limit:
            break
        for variant, mode, keys in treatments(q, ranking, extra=i < extra_count):
            prompt = prompt_for(q, corpus, variant, keys)
            yield dict(
                id=q["id"],
                variant=variant,
                mode=mode,
                keys=keys,
                prompt=prompt,
                call=digest(context + prompt),
            )


def run(root: Path, stage: str):
    if stage == "freeze":
        freeze(root)
        return
    lock = root / f"{stage}-lock.json"
    locked = lock.exists()
    corpus = load("corpus")
    questions = load_questions(root, stage)
    ranks = None
    if stage == "confirmation":
        verify(
            ROOT / "bge/index.npy",
            "2dead24e1ef84c7400391e85bf25a2fdb56f11207c553bc5a5dfebde5bb5dc2f",
        )
        path = root / "ranks.json"
        ranks = read(path) if locked or path.exists() else rank(root, questions, corpus)
    size = "large" if stage == "large" else "small"
    folder = root / size
    folder.mkdir(exist_ok=True)
    config = model_config(size)
    inputs = list(tasks(stage, questions, corpus, ranks, config))
    plan = root / f"{stage}-plan.json"
    if locked or plan.exists():
        if read(plan) != inputs:
            raise ValueError("plan changed, use fresh folder")
    else:
        save(plan, inputs)

    start = time.perf_counter()
    prompts = {item["call"]: item["prompt"] for item in inputs}
    pending = []
    for key, prompt in prompts.items():
        target = folder / f"{key}.json"
        if not target.exists():
            if locked:
                raise ValueError(f"missing checkpoint in completed stage: {key}")
            pending.append((target, prompt))
            continue
        cached = read(target)
        if cached["prompt"] != prompt or cached["config"] != config:
            raise ValueError("checkpoint mismatch")

    if pending:
        with serve(size, folder) as generate:
            for i, (target, prompt) in enumerate(pending, 1):
                temp = target.with_suffix(".part")
                save(temp, dict(prompt=prompt, config=config, **generate(prompt)))
                temp.replace(target)
                if i % 50 == 0:
                    print(stage, i, len(pending), round(time.perf_counter() - start, 1), flush=True)

    checks = {key: checksum(folder / f"{key}.json") for key in prompts}
    record = dict(plan=checksum(plan), calls=checks)
    if stage == "confirmation":
        record["ranks"] = checksum(root / "ranks.json")
    if lock.exists():
        if record != read(lock):
            raise ValueError("completed output changed")
    else:
        save(lock, record)
    print(stage, len(inputs), len(checks), len(pending), time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "stage", choices=["freeze", "smoke", "development", "confirmation", "large"]
    )
    args = parser.parse_args()
    run(args.folder, args.stage)
