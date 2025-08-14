from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from joblib import load
from sklearn.datasets import load_iris


def timeit(fn, warmup=3, repeat=50):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    dt = time.perf_counter() - t0
    return dt / repeat  # seconds per call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.joblib")
    ap.add_argument("--onnx", default="models/best_model.onnx")
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 16, 128, 512])
    ap.add_argument("--repeat", type=int, default=100)
    args = ap.parse_args()

    # data
    iris = load_iris(as_frame=True)
    Xdf = iris.data
    feat_names = list(Xdf.columns)
    X = Xdf[feat_names].to_numpy(dtype=np.float32)

    # sklearn pipeline
    sk = load(args.model)

    # onnx runtime
    so = ort.SessionOptions()
    so.enable_mem_pattern = False  # more stable timings on small batches
    sess = ort.InferenceSession(
        Path(args.onnx).read_bytes(), sess_options=so, providers=["CPUExecutionProvider"]
    )
    onnx_in = sess.get_inputs()[0].name
    # onnx_outs = [out.name for out in sess.get_outputs()]

    print("\n=== Benchmark (lower is better) ===")
    print(f"batches: {args.batches} | repeat: {args.repeat}\n")
    print(
        "{:>8} | {:>12} | {:>12} | {:>12} | {:>12}".format(
            "batch", "sk_predict", "sk_proba", "onnx_proba", "throughput/s"
        )
    )
    print("-" * 70)

    rng = np.random.default_rng(0)
    for bs in args.batches:
        idx = rng.integers(0, len(X), size=bs)
        xb = X[idx]

        t_sk_pred = timeit(lambda: sk.predict(xb), repeat=args.repeat)
        # sklearn predict_proba may not exist for some estimators; guard it
        t_sk_proba = None
        if hasattr(sk, "predict_proba"):
            try:
                t_sk_proba = timeit(lambda: sk.predict_proba(xb), repeat=args.repeat)
            except Exception:
                t_sk_proba = None

        def onnx_call():
            out = sess.run(None, {onnx_in: xb})
            # With zipmap=False, probabilities are typically the last output
            probs = out[-1] if len(out) >= 1 else out[0]
            return probs

        t_onnx = timeit(onnx_call, repeat=args.repeat)
        thr = bs / t_onnx if t_onnx > 0 else float("inf")

        print(
            "{:8d} | {:12.6f} | {:12} | {:12.6f} | {:12.0f}".format(
                bs, t_sk_pred, f"{t_sk_proba:.6f}" if t_sk_proba is not None else "n/a", t_onnx, thr
            )
        )


if __name__ == "__main__":
    main()
