import { useEffect, useState } from 'react';
import { Columns2, SplitSquareHorizontal, Download, ScanLine } from 'lucide-react';

const VIEWS = [
  { key: 'overlay', label: 'Overlay', img: 'overlay', caption: 'Predicted hemorrhage (red, yellow contour) on the input slice' },
  { key: 'mask', label: 'Mask', img: 'predicted_mask', caption: 'Binary segmentation mask from the generator' },
  { key: 'probability', label: 'Probability', img: 'probability', caption: 'Per-pixel sigmoid output before thresholding' },
  { key: 'gt', label: 'Ground truth', img: 'ground_truth', caption: 'Expert-annotated hemorrhage mask', needsGt: true },
  { key: 'error', label: 'Error map', img: 'error_map', caption: 'Pixel-wise agreement with ground truth', needsGt: true },
];

function Pane({ title, sub, src, alt, children }) {
  return (
    <figure className="pane">
      <figcaption className="pane-head">
        <span className="pane-title">{title}</span>
        {sub && <span className="muted small mono">{sub}</span>}
      </figcaption>
      <div className="pane-img">
        {src ? <img src={src} alt={alt} /> : children}
      </div>
    </figure>
  );
}

function Compare({ before, after }) {
  const [pos, setPos] = useState(50);
  return (
    <div className="compare">
      <img src={before} alt="Input CT" />
      <div className="compare-top" style={{ clipPath: `inset(0 0 0 ${pos}%)` }}>
        <img src={after} alt="Segmentation overlay" />
      </div>
      <div className="compare-line" style={{ left: `${pos}%` }} />
      <span className="compare-tag left">Input</span>
      <span className="compare-tag right">Prediction</span>
      <input aria-label="Compare slider" type="range" min="0" max="100" value={pos} onChange={(e) => setPos(+e.target.value)} />
    </div>
  );
}

export default function DashboardGrid({ previewUrl, results, isProcessing }) {
  const [view, setView] = useState('overlay');
  const [mode, setMode] = useState('side');
  const imgs = results?.images;
  const hasGt = !!imgs?.ground_truth;

  useEffect(() => {
    if (!hasGt && (view === 'gt' || view === 'error')) setView('overlay');
  }, [hasGt, view]);

  const active = VIEWS.find((v) => v.key === view);
  const outSrc = imgs?.[active.img];
  const inputSrc = imgs?.raw_input || previewUrl;

  const download = () => {
    const a = document.createElement('a');
    if (!imgs?.overlay) return;
    a.href = imgs.overlay;
    a.download = 'hemoseg_overlay.png';
    a.click();
  };

  return (
    <div className="panel viewer">
      <div className="viewer-bar">
        <div className="tabs" role="tablist">
          {VIEWS.map((v) => (
            <button
              key={v.key}
              role="tab"
              aria-selected={view === v.key}
              className={`tab ${view === v.key ? 'active' : ''}`}
              disabled={!imgs || (v.needsGt && !hasGt) || mode === 'compare'}
              title={v.needsGt && !hasGt ? 'Needs a ground-truth mask' : v.caption}
              onClick={() => setView(v.key)}
            >
              {v.label}
            </button>
          ))}
        </div>
        <div className="viewer-actions">
          <div className="seg" role="group" aria-label="Layout">
            <button className={mode === 'side' ? 'active' : ''} onClick={() => setMode('side')} aria-label="Side by side" title="Side by side"><Columns2 size={15} /></button>
            <button className={mode === 'compare' ? 'active' : ''} onClick={() => setMode('compare')} disabled={!imgs} aria-label="Slider compare" title="Slider compare"><SplitSquareHorizontal size={15} /></button>
          </div>
          <button className="icon-btn" onClick={download} disabled={!imgs} aria-label="Download overlay" title="Download overlay PNG"><Download size={16} /></button>
        </div>
      </div>

      {mode === 'compare' && imgs ? (
        <div className="compare-wrap"><Compare before={imgs?.raw_input} after={imgs?.overlay} /></div>
      ) : (
        <div className={`panes ${isProcessing ? 'processing' : ''}`}>
          <Pane title="Input CT" sub={inputSrc ? '256 × 256 · model input' : null} src={inputSrc} alt="Input CT slice">
            <div className="empty"><ScanLine size={28} /><p>Select a sample or upload a slice</p></div>
          </Pane>
          <Pane title={active.label} sub={imgs ? active.caption : null} src={outSrc} alt={active.caption}>
            <div className="empty">
              {isProcessing ? <><div className="scanner" /><p>Running generator…</p></> : <><ScanLine size={28} /><p>Output appears here</p></>}
            </div>
          </Pane>
        </div>
      )}

      {imgs && view === 'error' && mode === 'side' && (
        <div className="legend">
          <span><i style={{ background: 'rgb(0,230,80)' }} />True positive</span>
          <span><i style={{ background: 'rgb(245,45,45)' }} />False positive</span>
          <span><i style={{ background: 'rgb(40,140,255)' }} />False negative</span>
        </div>
      )}
      {imgs && view === 'probability' && mode === 'side' && (
        <div className="legend"><span className="ramp" />0 <span className="muted">→</span> 1 hemorrhage probability</div>
      )}
    </div>
  );
}
