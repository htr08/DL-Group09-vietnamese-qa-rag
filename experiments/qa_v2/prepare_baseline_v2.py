import sys
import json
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

ROOT = Path(args.root)
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from scripts import preprocess_qa as pp


class NoSeg:
    def word_segment(self, text):
        return [text]


tokenizer = AutoTokenizer.from_pretrained(
    args.model,
    use_fast=False
)

assert tokenizer.bos_token_id == 0
assert tokenizer.sep_token_id == 2
assert tokenizer.pad_token_id == 1

segmenter = NoSeg()

output_dir = Path(args.output)
output_dir.mkdir(parents=True, exist_ok=True)

for split in ["train", "dev"]:

    source_path = (
        ROOT / "data/processed/viquad" /
        f"{split}.jsonl"
    )

    pp.process_split(
        split=split,
        input_path=source_path,
        output_dir=output_dir,
        model=segmenter,
        tokenizer=tokenizer,
        limit=None
    )

print("BASELINE PREPROCESSING COMPLETED")
