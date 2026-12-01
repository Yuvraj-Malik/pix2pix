import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { BENCHMARK } from '../lib/api';

const ROWS = [
  ['dice', 'Dice'],
  ['iou', 'IoU'],
  ['precision', 'Precision'],
  ['sensitivity', 'Recall'],
  ['specificity', 'Specificity'],
];

export default function MetricsPanel({ results }) {
  if (!results) {
    return (
      <div className="panel findings placeholder">
        <p className="muted">Findings and per-slice metrics appear after a run.</p>
      </div>
    );
  }
  const c = results.clinical;
  const m = results.metrics;
  const sliceScored = m.source === 'slice';

  return (
    <div className="findings-grid">
      <div className={`panel verdict ${c.detected ? 'pos' : 'neg'}`}>
        {c.detected ? <AlertTriangle size={20} /> : <CheckCircle2 size={20} />}
        <div>
          <p className="verdict-title">{c.detected ? 'Hemorrhage detected' : 'No hemorrhage detected'}</p>
          <p className="muted small">Threshold {c.threshold_used.toFixed(2)} · {results.meta.runtime_ms} ms on {results.meta.device.toUpperCase()}</p>
        </div>
      </div>

      <div className="panel stats">
        <div><p className="stat-v mono">{c.pixel_count.toLocaleString()}</p><p className="stat-l">Lesion pixels</p></div>
        <div><p className="stat-v mono">{c.area_percentage.toFixed(2)}%</p><p className="stat-l">Slice area</p></div>
        <div><p className="stat-v mono">{(c.confidence * 100).toFixed(1)}%</p><p className="stat-l">Mean confidence</p></div>
        <div><p className="stat-v mono">~{c.estimated_volume_ml.toFixed(2)} mL</p><p className="stat-l">Est. slice volume</p></div>
      </div>

      <div className="panel metrics">
        <div className="panel-head">
          <h3>{sliceScored ? 'This slice vs. ground truth' : 'Model benchmark'}</h3>
          <span className="muted small">{sliceScored ? 'bar marker = test-set mean' : 'held-out evaluation · add a mask to score this slice'}</span>
        </div>
        {ROWS.map(([k, label]) => (
          <div className="metric-row" key={k}>
            <span className="metric-l">{label}</span>
            <div className="bar">
              <div className="bar-fill" style={{ width: `${Math.max(0, Math.min(1, m[k])) * 100}%` }} />
              {sliceScored && <div className="bar-mark" style={{ left: `${BENCHMARK[k] * 100}%` }} title={`Benchmark ${BENCHMARK[k]}`} />}
            </div>
            <span className="metric-v mono">{m[k].toFixed(3)}</span>
          </div>
        ))}
        {sliceScored && (
          <p className="muted small mono cm">TP {m.tp} · FP {m.fp} · FN {m.fn} · TN {m.tn.toLocaleString()}</p>
        )}
      </div>
    </div>
  );
}
