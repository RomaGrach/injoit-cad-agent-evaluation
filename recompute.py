"""Recompute the two manuscript tables from paired decisions. Python 3, stdlib."""
import csv
import re
from collections import Counter
from pathlib import Path

MODELS = ("Qwen3-0.6B", "LittleLamb", "Hammer2.1-0.5b", "xLAM-1b-fc-r")
COLUMNS = ["case_id", "model", "expected", "s20_answer", "native_answer", "native_outcome"]


def read_pairs(path):
    groups = {model: {} for model in MODELS}
    reference = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected CSV header")
        for line, row in enumerate(reader, 2):
            if None in row or not all(row.values()):
                raise ValueError(f"Line {line}: missing or extra fields")
            case, model = row["case_id"], row["model"]
            expected, s20, native = row["expected"], row["s20_answer"], row["native_answer"]
            if model not in groups or case in groups[model] or not re.fullmatch(r"TEST-[A-Z]-[0-9]{3}", case):
                raise ValueError(f"Line {line}: invalid or duplicate model/case key")
            for answer in (expected, s20, native):
                if answer not in {"ABSTAIN", "INVALID"} and not re.fullmatch(r"T[0-9]{3}", answer):
                    raise ValueError(f"Line {line}: invalid answer label")
            if expected == "INVALID" or s20 == "INVALID":
                raise ValueError(f"Line {line}: invalid reference or S20 label")
            if reference.setdefault(case, expected) != expected:
                raise ValueError(f"Line {line}: inconsistent reference for {case}")
            outcome = {"ABSTAIN": "abstain", "INVALID": "format_error"}.get(native, "call")
            if outcome != row["native_outcome"]:
                raise ValueError(f"Line {line}: inconsistent native outcome")
            groups[model][case] = row
    if len(reference) != 120 or sum(x == "ABSTAIN" for x in reference.values()) != 12:
        raise ValueError("Expected 108 tool cases and 12 abstention cases")
    for model, records in groups.items():
        if records.keys() != reference.keys():
            raise ValueError(f"Incomplete case set for {model}")
    return groups


def summarize(records):
    transitions = Counter()
    false_calls = 0
    format_errors = 0
    for row in records:
        expected = row["expected"]
        transitions[row["s20_answer"] == expected, row["native_answer"] == expected] += 1
        false_calls += expected == "ABSTAIN" and row["native_outcome"] == "call"
        format_errors += row["native_outcome"] == "format_error"
    both = transitions[True, True]
    fixed = transitions[False, True]
    regressed = transitions[True, False]
    return (both + regressed, both + fixed, false_calls, format_errors), (
        both, fixed, regressed, transitions[False, False]
    )


def main():
    groups = read_pairs(Path(__file__).with_name("results.csv"))
    results = {model: summarize(group.values()) for model, group in groups.items()}
    for index, header in enumerate((
        "model\tS20_correct/120\tnative_correct/120\tnative_false_calls/12\tnative_format_errors/120",
        "model\tboth_correct\tfixed\tregressed\tboth_wrong",
    )):
        print(("Table I", "Table II")[index])
        print(header)
        for model in MODELS:
            print(model, *results[model][index], sep="\t")
        print()


if __name__ == "__main__":
    main()
