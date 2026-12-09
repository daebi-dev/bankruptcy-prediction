"""Smoke tests for the inference pipeline.

They run the three sample companies from the README through the same code
path the Streamlit app uses and check the documented model outputs.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frontend"))

import application_pipeline as ap  # noqa: E402

REQUIRED = ["year", "X1", "X2", "X3", "X5", "X6", "X7", "X8", "X9",
            "X10", "X11", "X12", "X14", "X15", "X17", "X18"]


def load_sample(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "datasets" / name)
    return df.sort_values("year").tail(6)[REQUIRED].reset_index(drop=True)


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("healthy_C_1.csv", 0.029),
        ("bankrupt_C_333.csv", 0.727),
        ("bankrupt_C_661.csv", 0.023),
    ],
)
def test_sample_companies_match_documented_scores(sample, expected):
    score = float(ap.compute_score(ap.hp_gru, load_sample(sample))[0][0])
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(expected, abs=0.005)


def test_feature_pipeline_shape():
    features, _, scaled = ap.get_configs(ap.hp_gru)
    s = ap.fill_data(load_sample("healthy_C_1.csv"))
    s = ap.build_features(features, s)
    s = ap.scale(scaled, s)
    seq = ap.build_sequence(s)
    assert seq.shape == (1, 6, 64)


def test_runs_from_any_working_directory(tmp_path, monkeypatch):
    # Streamlit Community Cloud and Docker do not guarantee the repo root as cwd.
    monkeypatch.chdir(tmp_path)
    score = float(ap.compute_score(ap.hp_gru, load_sample("healthy_C_1.csv"))[0][0])
    assert score == pytest.approx(0.029, abs=0.005)


def test_model_is_loaded_once():
    _, loss, _ = ap.get_configs(ap.hp_gru)
    assert ap.build_gru_model(loss) is ap.build_gru_model(loss)
