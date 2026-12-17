import random
from dataclasses import dataclass
from typing import Dict, List

RAW_NAMES = [
    "Mary", "John", "Alice", "Bob", "Emma", "Luke", "Sara", "Paul",
    "Mark", "Jane", "Adam", "Kate", "Eric", "Anna", "Ryan", "Lisa",
    "Nick", "Rose", "Jack", "Lucy", "Alex", "Nina", "Carl", "Beth",
    "Owen", "Ruby", "Cole", "Maya", "Sean", "Jade", "Liam", "Nora",
]
RAW_VALUES = [
    "red", "blue", "green", "gold", "pink", "gray", "black", "white",
    "brown", "silver", "purple", "orange", "yellow", "dark", "bright", "warm",
    "cold", "soft", "loud", "fast", "slow", "deep", "tall", "wide",
]
IOI_TEMPLATES = [
    "When {A} and {B} went to the store, {S2} gave a drink to",
    "After {A} and {B} left the park, {S2} handed the bag to",
    "While {A} and {B} sat at the table, {S2} passed a note to",
    "Before {A} and {B} drove to the office, {S2} sent a gift to",
    "Because {A} and {B} met at the cafe, {S2} bought a book for",
]
DELIMITER_STRS = {",", ":", ";", "=", " =", " ,", " :", " ;"}


@dataclass
class EvalSample:
    task: str
    clean_prompt: str
    corrupt_prompt: str
    target_token_id: int
    distractor_token_id: int
    meta: Dict


def filter_single_token(words: List[str], tokenizer) -> List[str]:
    return [w for w in words if len(tokenizer.encode(" " + w, add_special_tokens=False)) == 1]


def build_ioi_dataset(tokenizer, n_samples: int = 500, seed: int = 42) -> List[EvalSample]:
    rng = random.Random(seed)
    names = filter_single_token(RAW_NAMES, tokenizer)
    samples = []
    for i in range(n_samples):
        tmpl = IOI_TEMPLATES[i % len(IOI_TEMPLATES)]
        A, B = rng.sample(names, 2)
        if i % 2 == 0:
            clean = tmpl.format(A=A, B=B, S2=A)
            corrupt = tmpl.format(A=B, B=A, S2=B)
            target_str, distractor_str = B, A
        else:
            clean = tmpl.format(A=A, B=B, S2=B)
            corrupt = tmpl.format(A=B, B=A, S2=A)
            target_str, distractor_str = A, B

        clean_ids = tokenizer.encode(clean, add_special_tokens=False)
        corrupt_ids = tokenizer.encode(corrupt, add_special_tokens=False)
        assert len(clean_ids) == len(corrupt_ids)

        target_id = tokenizer.encode(" " + target_str, add_special_tokens=False)[0]
        distractor_id = tokenizer.encode(" " + distractor_str, add_special_tokens=False)[0]
        samples.append(EvalSample(
            task="ioi",
            clean_prompt=clean,
            corrupt_prompt=corrupt,
            target_token_id=target_id,
            distractor_token_id=distractor_id,
            meta={
                "io_pos": [idx for idx, tid in enumerate(clean_ids) if tid == target_id],
                "s_pos": [idx for idx, tid in enumerate(clean_ids) if tid == distractor_id],
                "seq_len": len(clean_ids),
            },
        ))
    return samples


def build_retrieval_dataset(tokenizer, n_samples: int = 512, num_keys: int = 8, seed: int = 42) -> List[EvalSample]:
    rng = random.Random(seed)
    names = filter_single_token(RAW_NAMES, tokenizer)
    values = filter_single_token(RAW_VALUES, tokenizer)
    samples = []
    for i in range(n_samples):
        keys = rng.sample(names, num_keys)
        vals = rng.sample(values, num_keys)
        slot = i % num_keys
        corrupt_vals = vals[1:] + vals[:1]

        clean_pairs = "; ".join(f"{k} = {v}" for k, v in zip(keys, vals))
        corrupt_pairs = "; ".join(f"{k} = {v}" for k, v in zip(keys, corrupt_vals))
        query_key = keys[slot]

        clean = f"Pairs: {clean_pairs}; Query: {query_key} ="
        corrupt = f"Pairs: {corrupt_pairs}; Query: {query_key} ="

        clean_ids = tokenizer.encode(clean, add_special_tokens=False)
        corrupt_ids = tokenizer.encode(corrupt, add_special_tokens=False)
        assert len(clean_ids) == len(corrupt_ids)

        target_id = tokenizer.encode(" " + vals[slot], add_special_tokens=False)[0]
        distractor_id = tokenizer.encode(" " + corrupt_vals[slot], add_special_tokens=False)[0]
        key_tid = tokenizer.encode(" " + query_key, add_special_tokens=False)[0]

        key_occ = [idx for idx, tid in enumerate(clean_ids) if tid == key_tid]
        val_occ = [idx for idx, tid in enumerate(clean_ids) if tid == target_id]
        samples.append(EvalSample(
            task="retrieval",
            clean_prompt=clean,
            corrupt_prompt=corrupt,
            target_token_id=target_id,
            distractor_token_id=distractor_id,
            meta={
                "key_slot": slot,
                "num_keys": num_keys,
                "target_key_pos": key_occ[0],
                "target_val_pos": val_occ[0],
                "query_key_pos": key_occ[-1],
                "seq_len": len(clean_ids),
            },
        ))
    return samples