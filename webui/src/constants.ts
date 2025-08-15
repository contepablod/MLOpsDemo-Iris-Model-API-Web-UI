export type FeatureName =
  | "sepal length (cm)"
  | "sepal width (cm)"
  | "petal length (cm)"
  | "petal width (cm)";

export const FEATURE_ORDER: FeatureName[] = [
  "sepal length (cm)",
  "sepal width (cm)",
  "petal length (cm)",
  "petal width (cm)",
];

// Reasonable bounds for Iris inputs
export const BOUNDS: Record<FeatureName, [number, number]> = {
  "sepal length (cm)": [4.0, 8.0],
  "sepal width (cm)":  [2.0, 4.5],
  "petal length (cm)": [1.0, 7.0],
  "petal width (cm)":  [0.1, 2.5],
};

export const SAMPLE_ROW: Record<FeatureName, number> = {
  "sepal length (cm)": 5.1,
  "sepal width (cm)":  3.5,
  "petal length (cm)": 1.4,
  "petal width (cm)":  0.2,
};

export function clamp(v: number, lo: number, hi: number) {
  if (Number.isNaN(v)) return lo;
  return Math.max(lo, Math.min(hi, v));
}
