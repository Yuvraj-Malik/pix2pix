import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import Github from './components/GithubIcon';
import Header from './components/Header';
import UploadZone from './components/UploadZone';
import DashboardGrid from './components/DashboardGrid';
import MetricsPanel from './components/MetricsPanel';
import Method from './components/Method';
import { API_BASE, apiUrl, BENCHMARK, REPO_URL, AUTHOR_URL } from './lib/api';

const MAX_MB = 200;
const ACCEPTED = ['image/png', 'image/jpeg', 'image/jpg'];
const isNifti = (f) => /\.nii(\.gz)?$/i.test(f?.name || '');

export default function App() {
  const [backendInfo, setBackendInfo] = useState(null);
  const [checking, setChecking] = useState(true);
  const [samples, setSamples] = useState([]);

  const [selectedSampleId, setSelectedSampleId] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [groundTruthFile, setGroundTruthFile] = useState(null);
  const [threshold, setThreshold] = useState(0.5);

  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState(null);
  const [uiError, setUiError] = useState('');
  const objectUrl = useRef(null);

  const checkHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error();
      setBackendInfo(await res.json());
      if (!samples.length) {
        const s = await fetch(`${API_BASE}/api/samples`).then((r) => r.json());
        setSamples(s);
      }
    } catch {
      setBackendInfo(null);
    } finally {
      setChecking(false);
    }
  }, [samples.length]);

  useEffect(() => {
    checkHealth();
    // Free-tier hosts cold-start: keep polling until the model is up.
    const id = setInterval(checkHealth, backendInfo ? 30000 : 5000);
    return () => clearInterval(id);
  }, [checkHealth, backendInfo]);

  const revoke = () => {
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = null;
  };

  const runInference = useCallback(async ({ sampleId, file, gt, thr }) => {
    setIsProcessing(true);
    setUiError('');
    try {
      let res;
      if (sampleId) {
        res = await fetch(`${API_BASE}/api/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sample_id: sampleId, threshold: thr }),
        });
      } else {
        const fd = new FormData();
        fd.append('file', file);
        if (gt) fd.append('ground_truth', gt);
        fd.append('threshold', thr);
        res = await fetch(`${API_BASE}/api/predict`, { method: 'POST', body: fd });
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.success) throw new Error(data.error || `Server returned ${res.status}`);
      setResults(data);
    } catch (err) {
      setUiError(backendInfo ? `Inference failed: ${err.message}` : 'The model server is offline or still waking up. Try again in a few seconds.');
    } finally {
      setIsProcessing(false);
    }
  }, [backendInfo]);

  const handleSelectSample = (id) => {
    revoke();
    setSelectedSampleId(id);
    setSelectedFile(null);
    setGroundTruthFile(null);
    const s = samples.find((x) => x.id === id);
    setPreviewUrl(apiUrl(s?.image_url || `/api/samples/${id}.png`));
    setResults(null);
    runInference({ sampleId: id, thr: threshold });
  };

  const handleFile = (file) => {
    if (!file) return;
    if (!ACCEPTED.includes(file.type) && !isNifti(file)) return setUiError('Please upload a PNG, JPEG or NIfTI (.nii / .nii.gz) file.');
    if (file.size > MAX_MB * 1024 * 1024) return setUiError(`File is larger than ${MAX_MB} MB.`);
    revoke();
    objectUrl.current = isNifti(file) ? null : URL.createObjectURL(file);
    setUiError('');
    setSelectedSampleId(null);
    setSelectedFile(file);
    setGroundTruthFile(null);
    setPreviewUrl(objectUrl.current);
    setResults(null);
  };

  const handleClear = () => {
    revoke();
    setSelectedFile(null);
    setSelectedSampleId(null);
    setGroundTruthFile(null);
    setPreviewUrl(null);
    setResults(null);
    setUiError('');
  };

  const handleAnalyze = () =>
    runInference({ sampleId: selectedSampleId, file: selectedFile, gt: groundTruthFile, thr: threshold });

  return (
    <div id="top">
      <Header backendInfo={backendInfo} checking={checking} />

      <section className="hero">
        <p className="eyebrow">Deep learning · Medical imaging</p>
        <h1>Intracranial hemorrhage segmentation with a <span className="hl">Pix2Pix GAN</span></h1>
        <p className="lead">
          A conditional GAN that translates a head CT slice directly into a pixel-level bleed mask.
          Pick a sample or upload a slice — inference runs live on the trained PyTorch generator.
        </p>
        <div className="hero-cta">
          <a href="#demo" className="btn-primary">Try the demo <ArrowRight size={16} /></a>
          <a href={REPO_URL} target="_blank" rel="noreferrer" className="btn-ghost"><Github size={16} /> Source</a>
        </div>
        <dl className="kpis">
          <div><dt>Dice</dt><dd className="mono">{BENCHMARK.dice.toFixed(3)}</dd></div>
          <div><dt>Recall</dt><dd className="mono">{BENCHMARK.sensitivity.toFixed(3)}</dd></div>
          <div><dt>Specificity</dt><dd className="mono">{BENCHMARK.specificity.toFixed(3)}</dd></div>
          <div><dt>Model</dt><dd className="mono">U-Net + PatchGAN</dd></div>
        </dl>
      </section>

      <section id="demo" className="section demo">
        {!backendInfo && !checking && (
          <div className="banner" role="status">
            <span>The model server is waking up (free hosting sleeps when idle). This page will connect automatically.</span>
            <button type="button" className="link-btn" onClick={checkHealth}>Retry now</button>
          </div>
        )}
        <div className="demo-grid">
          <UploadZone
            samples={samples}
            selectedSampleId={selectedSampleId}
            onSelectSample={handleSelectSample}
            onFileSelect={handleFile}
            selectedFile={selectedFile}
            previewUrl={previewUrl}
            onClear={handleClear}
            groundTruthFile={groundTruthFile}
            onGroundTruthSelect={setGroundTruthFile}
            threshold={threshold}
            onThresholdChange={setThreshold}
            onAnalyze={handleAnalyze}
            isProcessing={isProcessing}
            canRun={!!(selectedFile || selectedSampleId)}
            uiError={uiError}
          />
          <div className="demo-main">
            <DashboardGrid previewUrl={previewUrl} results={results} isProcessing={isProcessing} />
            <MetricsPanel results={results} />
          </div>
        </div>
      </section>

      <Method />

      <footer className="footer">
        <p>Built by <a href={AUTHOR_URL} target="_blank" rel="noreferrer">Yuvraj Malik</a> · PyTorch · Flask · React</p>
        <p className="muted small">Research demo only — not a medical device and not for clinical decisions.</p>
      </footer>
    </div>
  );
}
