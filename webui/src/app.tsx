import React, { useEffect, useState } from "react";
import { FEATURE_ORDER, BOUNDS, SAMPLE_ROW, clamp, FeatureName } from "./constants";
import { emptyRow, predictMerged, PredictMergedItem } from "./api";

type Row = Record<FeatureName, number>;

export default function App() {
  const [rows, setRows] = useState<Row[]>(() => {
    const saved = localStorage.getItem("rows");
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      } catch {}
    }
    return [{ ...SAMPLE_ROW }];
  });

  const [results, setResults] = useState<PredictMergedItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    localStorage.setItem("rows", JSON.stringify(rows));
  }, [rows]);

  const addRow = () => setRows(r => [...r, emptyRow()]);
  const removeRow = (idx: number) => setRows(r => r.filter((_, i) => i !== idx));
  const useSample = () => { setRows([{ ...SAMPLE_ROW }]); setResults([]); };
  const resetAll = () => { setRows([emptyRow()]); setResults([]); localStorage.removeItem("rows"); };

  async function handlePredict() {
    setError(null);
    setLoading(true);
    try {
      // clamp to valid bounds
      const payload: Row[] = rows.map(row => {
        const cleaned = {} as Row;
        for (const k of FEATURE_ORDER) {
          const [lo, hi] = BOUNDS[k];
          cleaned[k] = clamp(Number(row[k]), lo, hi);
        }
        return cleaned;
      });

      const merged = await predictMerged(payload);
      setResults(merged);
    } catch (e: any) {
      setError(e?.message ?? String(e));
      setResults([]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <h1>Iris (Fisher Dataset) Classifier</h1>
      <p className="muted">Enter values and click <strong>Predict</strong>. Probabilities show if the model supports them.</p>

      {error && <div role="alert" className="alert">{error}</div>}

      <div className="table-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th>#</th>
              {FEATURE_ORDER.map(col => <th key={col}>{col}</th>)}
              <th></th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rIdx) => (
              <tr key={rIdx}>
                <td>{rIdx + 1}</td>
                {FEATURE_ORDER.map((col) => {
                  const [lo, hi] = BOUNDS[col];
                  const value = Number.isFinite(row[col]) ? row[col] : lo;
                  return (
                    <td key={col}>
                      <input
                        type="number"
                        step={0.1}
                        min={lo}
                        max={hi}
                        value={value}
                        onChange={(e) => {
                          const v = clamp(parseFloat(e.target.value), lo, hi);
                          const next = [...rows];
                          next[rIdx] = { ...next[rIdx], [col]: v };
                          setRows(next);
                        }}
                        aria-label={`${col} row ${rIdx + 1}`}
                      />
                    </td>
                  );
                })}
                <td>
                  <button className="icon" onClick={() => removeRow(rIdx)} title="Remove row">×</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="actions">
        <button onClick={addRow}>+ Add row</button>
        <button className="primary" onClick={handlePredict} disabled={loading || rows.length === 0}>
          {loading ? "Predicting…" : "Predict"}
        </button>
        <button onClick={useSample}>Use sample</button>
        <button onClick={resetAll}>Reset</button>
      </div>

      {results.length > 0 && (
        <>
          <h3>Results</h3>
          {results.map((res, i) => {
            const pairs = res.probs ? Object.entries(res.probs).sort((a,b)=>b[1]-a[1]) : [];
            return (
              <div className="card" key={i}>
                <div><strong>Row {i + 1}</strong></div>
                <div className="mb4">Label: <em>{res.prediction_label}</em> (id {res.prediction_id})</div>
                {res.prediction_confidence != null && (
                  <div className="mb8">Confidence: {res.prediction_confidence.toFixed(3)}</div>
                )}
                {pairs.length > 0 ? (
                  <div>
                    {pairs.map(([label, p]) => {
                      const pct = Math.max(0, Math.min(100, Math.round(p * 100)));
                      const isPred = label === res.prediction_label;
                      return (
                        <div className="bar" key={label}>
                          <div className="bar-line">
                            <div className={`bar-fill ${isPred ? "is-pred" : ""}`} style={{ width: `${pct}%` }} />
                          </div>
                          <div className="bar-meta">
                            <span>{label}</span>
                            <span>{p.toFixed(3)}</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="muted">Probabilities not available.</div>
                )}
              </div>
            );
          })}
        </>
      )}
    </div>
  );
}

/* ---------------- styles ---------------- */

const thStyle: React.CSSProperties = {
  textAlign: "left",
  padding: "8px 6px",
  fontWeight: 600,
  fontSize: 14,
  borderBottom: "1px solid #ddd",
  whiteSpace: "nowrap",
};

const tdStyle: React.CSSProperties = {
  padding: "6px",
  verticalAlign: "middle",
};

const inputStyle: React.CSSProperties = {
  width: 120,
  padding: "6px 8px",
  borderRadius: 6,
  border: "1px solid #ccc",
  fontSize: 14,
};

const btnBase: React.CSSProperties = {
  padding: "8px 12px",
  borderRadius: 8,
  border: "1px solid #c9c9c9",
  background: "#f7f7f7",
  cursor: "pointer",
  fontSize: 14,
};

const btnStyle: React.CSSProperties = { ...btnBase };

const primaryBtn: React.CSSProperties = {
  ...btnBase,
  background: "#4c6ef5",
  color: "white",
  border: "1px solid #3d59c9",
};

const iconBtn: React.CSSProperties = {
  ...btnBase,
  width: 36,
  height: 32,
  padding: 0,
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
};

const card: React.CSSProperties = {
  border: "1px solid #e5e7eb",
  borderRadius: 8,
  padding: 12,
  marginBottom: 12,
  background: "white",
  boxShadow: "0 1px 2px rgba(0,0,0,0.04)",
};
