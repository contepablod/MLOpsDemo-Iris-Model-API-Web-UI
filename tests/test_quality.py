import json

import numpy as np
import pandas as pd

from ml_project.src.quality import (
    compute_reference_stats,
    drift_report,
    validate_df_basic,
)


def test_validate_df_basic_ok_and_issues(tmp_path):
    df = pd.DataFrame(
        {
            "sepal length (cm)": [5.1, 4.9, 5.0],
            "sepal width (cm)": [3.5, 3.0, 3.2],
            "petal length (cm)": [1.4, 1.4, 1.3],
            "petal width (cm)": [0.2, 0.2, 0.2],
        }
    )
    ok = validate_df_basic(df)
    assert ok.passed

    df_bad = df.copy()
    df_bad.loc[1, "sepal length (cm)"] = np.nan
    df_bad["extra"] = [1, 2, 3]  # ignored
    res = validate_df_basic(df_bad)
    assert not res.passed
    assert any("Nulls in sepal length (cm)" in s for s in res.issues)


def test_ref_stats_and_drift_report():
    df = pd.DataFrame(
        {
            "sepal length (cm)": np.linspace(4.5, 7.5, 50),
            "sepal width (cm)": np.linspace(2.0, 4.5, 50),
            "petal length (cm)": np.linspace(1.0, 6.5, 50),
            "petal width (cm)": np.linspace(0.1, 2.5, 50),
        }
    )
    stats = compute_reference_stats(df, n_bins=8)
    assert "bins" in stats and "moments" in stats
    rep_same = drift_report(df, stats)
    assert rep_same["overall"]["mean_psi"] is not None
    # Same data should have very low PSI
    assert rep_same["overall"]["mean_psi"] < 0.05

    # Shifted distribution -> higher PSI
    df_shift = df.copy()
    df_shift["sepal length (cm)"] += 1.0
    rep_shift = drift_report(df_shift, stats)
    assert rep_shift["overall"]["mean_psi"] >= rep_same["overall"]["mean_psi"]


def test_validate_with_gx_graceful_when_missing(tmp_path):
    # No GE installed or suite not present -> returns None
    df = pd.DataFrame(
        {
            "sepal length (cm)": [5.1, 4.9],
            "sepal width (cm)": [3.5, 3.0],
            "petal length (cm)": [1.4, 1.4],
            "petal width (cm)": [0.2, 0.2],
        }
    )
    from ml_project.src.quality import validate_with_gx

    out = validate_with_gx(df, tmp_path / "no_suite.json")
    assert out is None


def test_validate_with_gx_minimal_suite_file(tmp_path):
    suite = {
        "expectations": [
            {
                "expectation_type": "expect_columns_to_exist",
                "kwargs": {
                    "column_list": [
                        "sepal length (cm)",
                        "sepal width (cm)",
                        "petal length (cm)",
                        "petal width (cm)",
                    ]
                },
            }
        ]
    }
    p = tmp_path / "suite.json"
    p.write_text(json.dumps(suite), encoding="utf-8")

    from ml_project.src.quality import validate_with_gx

    # If GE not installed -> None, otherwise a ValidationResult(passed=True)
    out = validate_with_gx(
        pd.DataFrame(
            {
                "sepal length (cm)": [5.1],
                "sepal width (cm)": [3.5],
                "petal length (cm)": [1.4],
                "petal width (cm)": [0.2],
            }
        ),
        p,
    )
    assert (out is None) or (out.passed is True)
