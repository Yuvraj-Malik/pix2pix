import { useRef, useState } from 'react';
import { UploadCloud, X, Play, Loader2, FileCheck2, Plus } from 'lucide-react';
import { apiUrl } from '../lib/api';

export default function UploadZone({
  samples, selectedSampleId, onSelectSample,
  onFileSelect, selectedFile, previewUrl, onClear,
  groundTruthFile, onGroundTruthSelect,
  threshold, onThresholdChange,
  onAnalyze, isProcessing, canRun, uiError,
}) {
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef(null);
  const gtRef = useRef(null);
  const isUpload = selectedFile && !selectedSampleId;

  return (
    <div className="panel input-panel">
      <div className="panel-head">
        <h3>Input</h3>
        <span className="muted mono">PNG / JPG / NIfTI · axial head CT</span>
      </div>

      <p className="label">Sample slices</p>
      <div className="sample-grid">
        {samples.map((s) => (
          <button
            key={s.id}
            type="button"
            className={`sample ${selectedSampleId === s.id ? 'active' : ''}`}
            onClick={() => onSelectSample(s.id)}
            disabled={isProcessing}
          >
            <img src={apiUrl(s.image_url)} alt={s.name} loading="lazy" />
            <span className="sample-meta">
              <span className="sample-name">{s.name}</span>
              <span className={`tag ${s.type === 'negative' ? 'neg' : 'pos'}`}>{s.type === 'negative' ? 'No bleed' : 'ICH'}</span>
            </span>
          </button>
        ))}
        {samples.length === 0 && <p className="muted small">Samples load once the model is online.</p>}
      </div>

      <p className="label">Or upload your own</p>
      {isUpload ? (
        <div className="file-chip">
          {previewUrl && <img src={previewUrl} alt="" />}
          <div>
            <p className="file-name">{selectedFile.name}</p>
            <p className="muted small mono">{(selectedFile.size / 1024).toFixed(1)} KB</p>
          </div>
          <button type="button" className="icon-btn" onClick={onClear} aria-label="Remove file"><X size={16} /></button>
        </div>
      ) : (
        <div
          role="button"
          tabIndex={0}
          className={`dropzone ${dragOver ? 'over' : ''}`}
          onClick={() => fileRef.current?.click()}
          onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => { e.preventDefault(); setDragOver(false); onFileSelect(e.dataTransfer.files?.[0]); }}
        >
          <UploadCloud size={22} />
          <span><strong>Drop a CT slice</strong> or click to browse</span>
          <span className="muted small">Brain-windowed (−100 to 200 HU) works best · max 20 MB</span>
        </div>
      )}
      <input ref={fileRef} type="file" accept="image/png,image/jpeg,.nii,.gz" hidden onChange={(e) => { onFileSelect(e.target.files?.[0]); e.target.value = ''; }} />

      {isUpload && (
        <div className="gt-row">
          {groundTruthFile ? (
            <span className="gt-chip"><FileCheck2 size={14} /> {groundTruthFile.name}
              <button type="button" onClick={() => onGroundTruthSelect(null)} aria-label="Remove mask"><X size={12} /></button>
            </span>
          ) : (
            <button type="button" className="link-btn" onClick={() => gtRef.current?.click()}>
              <Plus size={14} /> Add ground-truth mask to score this slice
            </button>
          )}
          <input ref={gtRef} type="file" accept="image/png,image/jpeg,.nii,.gz" hidden onChange={(e) => { onGroundTruthSelect(e.target.files?.[0] || null); e.target.value = ''; }} />
        </div>
      )}

      <div className="threshold">
        <div className="threshold-head">
          <label htmlFor="thr" className="label">Mask threshold</label>
          <span className="mono">{threshold.toFixed(2)}</span>
        </div>
        <input id="thr" type="range" min="0.1" max="0.9" step="0.05" value={threshold} onChange={(e) => onThresholdChange(parseFloat(e.target.value))} />
        <div className="threshold-scale muted small"><span>More sensitive</span><span>More specific</span></div>
      </div>

      {uiError && <p className="error" role="alert">{uiError}</p>}

      <button type="button" className="btn-primary" onClick={onAnalyze} disabled={!canRun || isProcessing}>
        {isProcessing ? <><Loader2 size={16} className="spin" /> Segmenting…</> : <><Play size={16} /> Run segmentation</>}
      </button>
    </div>
  );
}
