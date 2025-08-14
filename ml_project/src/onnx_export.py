# ml_project/src/onnx_export.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

from joblib import load
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

DEFAULT_IN = "models/best_model.joblib"
DEFAULT_META = "models/metadata.json"
DEFAULT_OUT = "models/best_model.onnx"


def sanitize_pipeline_for_onnx(pipe: Pipeline) -> Pipeline:
    """Remove unsupported 'passthrough' strings and unwrap CalibratedClassifierCV."""
    steps = []
    # preprocess step: keep only if it's a real transformer (not the string 'passthrough')
    if "preprocess" in pipe.named_steps:
        pre = pipe.named_steps["preprocess"]
        if not isinstance(pre, str):  # keep StandardScaler, etc.
            steps.append(("preprocess", pre))

    # model step: unwrap calibration if present
    model = pipe.named_steps["model"]
    if isinstance(model, CalibratedClassifierCV):
        model = model.estimator  # ONNX export often can't represent calibration layer

    steps.append(("model", model))
    return Pipeline(steps=steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--meta", dest="meta", default=DEFAULT_META)
    ap.add_argument("--out", dest="out", default=DEFAULT_OUT)
    ap.add_argument("--opset", type=int, default=13)
    args = ap.parse_args()

    pipe: Pipeline = load(args.inp)
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    n_features = len(meta["feature_names"])

    safe_pipe = sanitize_pipeline_for_onnx(pipe)

    initial_types = [("input", FloatTensorType([None, n_features]))]
    # Disable ZipMap so probabilities come as an ndarray, not a dict
    options = {id(safe_pipe.named_steps["model"]): {"zipmap": False}}

    onx = convert_sklearn(
        safe_pipe,
        initial_types=initial_types,
        target_opset=args.opset,
        options=options,
    )
    Path(args.out).write_bytes(onx.SerializeToString())
    print(
        f"Saved ONNX → {args.out} | opset={args.opset} | n_features={n_features} | "
        f"steps={[name for name, _ in safe_pipe.steps]}"
    )


if __name__ == "__main__":
    main()
