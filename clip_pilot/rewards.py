"""Rewards and group statistics. Standard library only, so the tests run without torch."""

import math
import re

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def to_number(text):
    text = text.replace(",", "").rstrip(".")
    try:
        return float(text)
    except ValueError:
        return None


def extract_answer(text):
    """Number after the last '####', else the last number in the text."""
    if "####" in text:
        found = NUMBER.findall(text.rsplit("####", 1)[1])
        if found:
            return to_number(found[0])
    found = NUMBER.findall(text)
    return to_number(found[-1]) if found else None


def gold_answer(answer_field):
    return to_number(NUMBER.findall(answer_field.rsplit("####", 1)[1])[0])


def correctness(text, gold):
    value = extract_answer(text)
    return 1.0 if value is not None and gold is not None and abs(value - gold) < 1e-6 else 0.0


def brevity(n_tokens, max_tokens, floor=0):
    """Falls with the length. Responses shorter than the floor get the reward of the floor."""
    return 1.0 - min(max(n_tokens, floor), max_tokens) / max_tokens


def standardize(values):
    """Population standardization over one group. All zeros when the group has no variance."""
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    if std < 1e-8:
        return [0.0] * len(values)
    return [(v - mean) / std for v in values]


def channel_terms(rewards, weights, group):
    """rewards: one list per channel over all responses, in group order. Returns c[k][j] = w_k * A^(k)_j."""
    terms = []
    for values, weight in zip(rewards, weights):
        out = []
        for start in range(0, len(values), group):
            out += [weight * a for a in standardize(values[start:start + group])]
        terms.append(out)
    return terms


def sign_conflict(column):
    return any(c > 0 for c in column) and any(c < 0 for c in column)
