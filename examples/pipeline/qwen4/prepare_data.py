"""Prepare fixed-window FineWeb-Edu training data with the checkpoint tokenizer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from tools.datasets.corpus import tokenize, write_meta

from .settings import CHECKPOINT, DATA, TOKENS

DATASET = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SHARD = "sample/10BT/000_00000.parquet"


def main():
    if DATA.exists():
        raise FileExistsError(f"Choose an empty destination for QWEN_DATA: {DATA}")
    tokenizer_dir = CHECKPOINT / "tokenizer-compat"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    # The text decoder resets lexical history at the document EOS.
    config = json.loads((CHECKPOINT / "config.json").read_text())
    eos = config["text_config"]["eos_token_id"]
    tokenizer.eos_token = tokenizer.convert_ids_to_tokens(eos)
    shard = hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA.parent) as temporary:
        corpus = Path(temporary) / "corpus"
        # Cover 53 updates at 256K or 13 updates for the distributed examples.
        counts = tokenize(
            tokenizer,
            [shard],
            corpus,
            val_tokens=0,
            max_train_tokens=max(14_000_000, 14 * TOKENS),
        )
        write_meta(
            corpus,
            tokenizer,
            str(tokenizer_dir),
            counts,
            dataset=DATASET,
            revision=REVISION,
        )
        corpus.rename(DATA)
    print(f"Wrote {counts['train_tokens']:,} training tokens to {DATA}")


if __name__ == "__main__":
    main()
