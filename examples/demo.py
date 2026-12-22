"""Run two small extractive QA baselines against the same lexical retriever."""

import json
import re
from pathlib import Path


def tokens(text):
    return set(re.findall(r"\w+", text.casefold()))


def run():
    output = {"gold": [], "always": [], "guarded": []}
    root = Path(__file__).parent
    for line in (root / "routes.txt").read_text(encoding="utf-8-sig").splitlines():
        lang, a, b, *questions = line.split("|")
        docs = {lang + "-a": a, lang + "-b": b}
        for index, question in enumerate(questions):
            key = f"{lang}-{index}"
            output["gold"].append(
                dict(
                    id=key,
                    lang=lang,
                    question=question,
                    answers=[["08:15"], ["09:30"], []][index],
                    evidence=[[lang + "-a"], [lang + "-b"], []][index],
                )
            )
            query = tokens(question)
            rank = sorted(docs, key=lambda doc: -len(query & tokens(docs[doc])))
            best, other = rank
            tied = len(tokens(docs[best]) & query) == len(tokens(docs[other]) & query)
            for name in ("always", "guarded"):
                skip = name == "guarded" and tied
                answer = None if skip else re.search(r"\d\d:\d\d", docs[best])[0]
                output[name].append(
                    dict(
                        id=key,
                        retrieved=rank,
                        context=[best],
                        answer=answer,
                        citations=[] if skip else [best],
                    )
                )
    # Simulate the context builder dropping a correctly retrieved timetable.
    output["dropped"] = [
        row | dict(context=[], answer=None, citations=[]) if row["id"] == "en-0" else row
        for row in output["guarded"]
    ]
    for name, rows in output.items():
        (root / (name + ".jsonl")).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    run()
