"""Pinned historical AIS Bench evaluation, independent of the HYPIC worker."""

from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path


EVALUATOR_SHA256 = "9c8cf4204964220acd31adc8a3f73332374f123e1b8681a522b33eff33504cc0"
DATASETS = {
    "gsm8k": {"samples": 1319, "repetitions": 3, "stop": ["Question"],
              "source_sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"},
    "longbenchv2": {"samples": 127, "repetitions": 3, "stop": [],
                    "source_sha256": "cdaa9e98deaefbba86f5eadeb287dd2ae90ed8f33313587dc547218b770fa39a"},
}


@lru_cache(maxsize=1)
def historical_evaluator():
    path = Path(__file__).with_name("historical_protocol") / "hypic_quality_eval.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != EVALUATOR_SHA256:
        raise ValueError("historical evaluator differs from its frozen source identity")
    spec = importlib.util.spec_from_file_location("hypic_frozen_ais_ruler", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_historical_case(dataset, sample):
    if dataset not in DATASETS:
        raise ValueError("unknown historical task dataset")
    return historical_evaluator().build_case(dataset, sample)


def score_historical_case(dataset, response_text, expected):
    if dataset not in DATASETS or not isinstance(response_text, str) or not isinstance(expected, str):
        raise ValueError("historical scoring requires a known dataset, text and string reference")
    return historical_evaluator().score_case(dataset, response_text, expected)
