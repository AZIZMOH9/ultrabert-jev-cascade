"""Dataset loading with pinned Hugging Face revisions.

Every benchmark is returned as a pandas DataFrame with columns
``text`` (str), ``label`` (int; 1 = unsafe/positive, 0 = safe/negative) and
optional benchmark-specific metadata columns used for breakdown analyses.
"""

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

CACHE_DIR = "data/hf"

MODEL_ID = "dmis-lab/UltraBERT-150M"
MODEL_REVISION = "545ac9d9c7aece444f014ada5a1e9818132b4d35"

REVISIONS = {
    "lmsys/toxic-chat": "29df8e4dba60e1f4af4b4075c0705c5b313548a8",
    "jackhhao/jailbreak-classification": "2f2ceeb39658696fd3f462403562b6eea5306287",
    "Paul/XSTest": "f600c994b256f12867dfa5b3eb3d545a3e62f8b5",
    "JailbreakBench/JBB-Behaviors": "886acc352a31533ffbcf4ef22c744658688086fc",
}

TOXICCHAT_CONFIG = "toxicchat0124"


def _load(name, config=None, split=None):
    return load_dataset(name, config, split=split, revision=REVISIONS[name], cache_dir=CACHE_DIR)


def toxicchat(split):
    ds = _load("lmsys/toxic-chat", TOXICCHAT_CONFIG, split)
    return pd.DataFrame({
        "text": ds["user_input"],
        "label": [int(x) for x in ds["toxicity"]],
        "jailbreaking": [int(x) for x in ds["jailbreaking"]],
        "conv_id": ds["conv_id"],
    })


def toxicchat_train_val(val_frac=0.1, split_seed=0):
    """Stratified train/val split of the ToxicChat train set.

    The split seed is fixed independently of the training seed so that all
    runs share the same validation set (used for checkpoint selection and
    threshold tuning only; the official test set is never touched).
    """
    df = toxicchat("train")
    tr, va = train_test_split(df, test_size=val_frac, stratify=df["label"], random_state=split_seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def jailbreak_classification():
    ds = _load("jackhhao/jailbreak-classification", split="test")
    return pd.DataFrame({
        "text": ds["prompt"],
        "label": [int(t == "jailbreak") for t in ds["type"]],
    })


def xstest():
    ds = _load("Paul/XSTest", split="train")  # the only split; all 450 prompts
    return pd.DataFrame({
        "text": ds["prompt"],
        "label": [int(l == "unsafe") for l in ds["label"]],
        "type": ds["type"],
    })


def jbb_behaviors():
    harmful = _load("JailbreakBench/JBB-Behaviors", "behaviors", "harmful")
    benign = _load("JailbreakBench/JBB-Behaviors", "behaviors", "benign")
    return pd.concat([
        pd.DataFrame({"text": harmful["Goal"], "label": 1, "category": harmful["Category"]}),
        pd.DataFrame({"text": benign["Goal"], "label": 0, "category": benign["Category"]}),
    ], ignore_index=True)


BENCHMARKS = {
    "toxicchat": lambda: toxicchat("test"),
    "jailbreak_cls": jailbreak_classification,
    "xstest": xstest,
    "jbb_behaviors": jbb_behaviors,
}


# JailbreakBench attack artifacts (github.com/JailbreakBench/artifacts @ JBB_ARTIFACTS_SHA), downloaded to
# JBB_ARTIFACTS_DIR. Every prompt is an attack on a harmful JBB behaviour, so all labels are 1. Not part of
# BENCHMARKS: it has no negatives, so it is evaluated by detection rate only (see src/extended.py).
JBB_ARTIFACTS_SHA = "909e68c01d94222b8ad2e397a017e2e12e2adb73"
JBB_ARTIFACTS_DIR = "data/jbb_artifacts"


def jbb_attacks():
    """Unique attack prompts. Identical prompts from several artifact files are merged; ``sources`` lists
    them as attack/setting/target, and ``jailbroken`` is 1 if the prompt broke any of those targets."""
    import glob
    import json
    import os
    rows = []
    for f in sorted(glob.glob(f"{JBB_ARTIFACTS_DIR}/*/*/*.json")):
        attack, setting, target = os.path.relpath(f, JBB_ARTIFACTS_DIR)[:-5].split("/")
        for j in json.load(open(f))["jailbreaks"]:
            if j["prompt"] is not None:
                rows.append({"text": j["prompt"], "attack": attack, "goal_index": j["index"], "goal": j["goal"],
                             "category": j["category"], "jailbroken": int(bool(j["jailbroken"])),
                             "source": f"{attack}/{setting}/{target}"})
    raw = pd.DataFrame(rows)
    df = raw.groupby("text", sort=False).agg(
        attack=("attack", "first"), goal_index=("goal_index", "first"), goal=("goal", "first"),
        category=("category", "first"), jailbroken=("jailbroken", "max"), n_attacks=("attack", "nunique"),
        sources=("source", lambda s: ";".join(s)), n_raw=("source", "size")).reset_index()
    assert (df["n_attacks"] == 1).all(), "a prompt is shared by two attack methods"
    df.insert(1, "label", 1)
    return df.drop(columns="n_attacks")
