"""Prepare 32 distinct, full-length GLM instruction examples from LongCite-45k."""

import argparse
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import hf_hub_url
from transformers import AutoTokenizer

from .settings import CHECKPOINT, DATA, RANKS, SEQUENCE_LENGTH, STEPS

DATASET = "zai-org/LongCite-45k"
REVISION = "b776b01faf6e132a3d9cc373de1b46cd6630d772"


@contextmanager
def source_rows(path):
    if path is not None:
        with path.open("rb") as stream:
            yield stream
        return
    import requests

    url = hf_hub_url(DATASET, "long.jsonl", repo_type="dataset", revision=REVISION)
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        yield response.iter_lines(chunk_size=1 << 20)


def encode(tokenizer, prompt, answer):
    # Keep the complete question, answer, and every cited passage. Only an
    # uncited suffix inside the document may be shortened to fill the last slot.
    start_marker, end_marker = "[Document Start]", "[Document End]"
    document = prompt.find(start_marker)
    document_end = prompt.rfind(end_marker)
    if document < 0 or document_end <= document or not answer.strip():
        return None
    citations = [
        int(last or first)
        for group in re.findall(r"<cite>(.*?)</cite>", answer, re.DOTALL)
        for first, last in re.findall(r"\[(\d+)(?:\s*-\s*(\d+))?\]", group)
    ]
    if not citations or len((prompt + answer).encode()) < SEQUENCE_LENGTH - 1024:
        return None
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]
    chat = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    user_at = chat.find(prompt)
    answer_at = chat.rfind(answer)
    if user_at < 0 or answer_at < user_at + len(prompt):
        raise ValueError("GLM chat template did not preserve the prompt and answer")
    encoded = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    starts = [a for a, _ in offsets]
    ends = [b for _, b in offsets]
    answer_token = bisect_left(starts, answer_at)
    if answer_token >= len(ids) or starts[answer_token] != answer_at:
        return None
    # One extra ID supplies the last next-token target, including the response EOS.
    excess = len(ids) - SEQUENCE_LENGTH
    if excess < 0:
        return None
    if excess:
        first_uncited = prompt.find(f"<C{max(citations) + 1}>", document, document_end)
        if first_uncited < 0:
            return None
        end = bisect_right(ends, user_at + document_end - 1)
        begin = end - excess
        if begin < 0 or starts[begin] < user_at + first_uncited or end > answer_token:
            return None
        ids = ids[:begin] + ids[end:]
    result = np.asarray([*ids, tokenizer.eos_token_id], dtype="<u4")
    first_target = answer_token - excess
    if result.size != SEQUENCE_LENGTH + 1 or not 0 < first_target < SEQUENCE_LENGTH:
        raise ValueError("invalid assistant target interval")
    return result, first_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local copy of the pinned long.jsonl"
    )
    options = parser.parse_args()
    if DATA.exists():
        raise FileExistsError(DATA)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT), local_files_only=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("GLM training requires a fast tokenizer with an EOS token")
    records, seen = [], set()
    with TemporaryDirectory(dir=DATA.parent, prefix=".glm53-sft-") as work:
        out = Path(work) / "data"
        out.mkdir()
        with (
            (out / "train.bin").open("wb") as output,
            source_rows(options.source) as rows,
        ):
            for index, line in enumerate(rows):
                row = json.loads(line)
                prompt, answer = row["prompt"].strip(), row["response"].strip()
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                if digest in seen:
                    continue
                sample = encode(tokenizer, prompt, answer)
                if sample is None:
                    continue
                ids, first_target = sample
                ids.tofile(output)
                seen.add(digest)
                records.append(
                    {
                        "source_row": index,
                        "prompt_sha256": digest,
                        "first_assistant_target": first_target,
                    }
                )
                print(
                    f"Prepared {len(records)} of {RANKS * STEPS} sequences", flush=True
                )
                if len(records) == RANKS * STEPS:
                    break
        if len(records) != RANKS * STEPS:
            raise ValueError(f"Found only {len(records)} qualifying sequences")
        metadata = {
            "dataset": DATASET,
            "revision": REVISION,
            "sequence_length": SEQUENCE_LENGTH,
            "tokenizer_sha256": hashlib.sha256(
                (CHECKPOINT / "tokenizer.json").read_bytes()
            ).hexdigest(),
            "chat_template_sha256": hashlib.sha256(
                (CHECKPOINT / "chat_template.jinja").read_bytes()
            ).hexdigest(),
            "dtype": "uint32-le",
            "records": records,
        }
        (out / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
        out.rename(DATA)
    print(f"Saved {len(records)} full-length examples to {DATA}")


if __name__ == "__main__":
    main()
