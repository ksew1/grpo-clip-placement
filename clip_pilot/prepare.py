"""Download the model and GSM8K. Runs once, on a node with internet access.

python clip_pilot/prepare.py <target directory>
Writes <target>/models/qwen05 and <target>/data/{train,test}.jsonl.
"""

import json
import pathlib
import sys

from datasets import load_dataset
from huggingface_hub import snapshot_download


def main():
    target = pathlib.Path(sys.argv[1])
    snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=target / "models" / "qwen05",
                      allow_patterns=["*.json", "*.safetensors", "*.txt"])
    (target / "data").mkdir(parents=True, exist_ok=True)
    gsm = load_dataset("openai/gsm8k", "main")
    for split in ("train", "test"):
        with open(target / "data" / f"{split}.jsonl", "w") as handle:
            for row in gsm[split]:
                handle.write(json.dumps({"question": row["question"], "answer": row["answer"]}) + "\n")
        print(split, len(gsm[split]))


if __name__ == "__main__":
    main()
