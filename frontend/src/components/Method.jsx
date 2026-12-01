import { BENCHMARK } from '../lib/api';

const STEPS = [
  { k: '01', t: 'HU windowing', d: 'Raw CT clipped to [−100, 200] HU to suppress skull and isolate brain tissue, min-max scaled to [0, 1], resized to 256×256.' },
  { k: '02', t: 'U-Net generator', d: '5-level encoder–decoder with skip connections translates the CT slice directly into a hemorrhage mask (sigmoid output).' },
  { k: '03', t: 'PatchGAN critic', d: 'Judges (CT, mask) pairs on a 31×31 grid of 70×70 receptive fields, penalising blurry boundaries and forcing crisp edges.' },
  { k: '04', t: 'Recall-weighted loss', d: 'Weighted BCE puts a 30× penalty on missed bleed pixels, combined with Dice and adversarial terms to beat 98%+ class imbalance.' },
];

const ROWS = [
  ['Dice (F1)', BENCHMARK.dice, 'Overlap with expert masks'],
  ['Recall', BENCHMARK.sensitivity, '80% of bleed pixels captured'],
  ['Specificity', BENCHMARK.specificity, 'Healthy tissue left unflagged'],
  ['Precision', BENCHMARK.precision, 'Deliberately conservative borders'],
  ['IoU (Jaccard)', BENCHMARK.iou, 'Across non-contiguous lesions'],
];

export default function Method() {
  return (
    <>
      <section id="method" className="section">
        <div className="section-head">
          <p className="eyebrow">Method</p>
          <h2>Segmentation framed as image-to-image translation</h2>
          <p className="lead">Standard segmentation nets collapse to empty masks when over 98% of a head CT is background. A conditional GAN with a recall-weighted objective keeps small bleeds alive.</p>
        </div>
        <div className="steps">
          {STEPS.map((s) => (
            <article key={s.k} className="step">
              <span className="mono step-k">{s.k}</span>
              <h4>{s.t}</h4>
              <p>{s.d}</p>
            </article>
          ))}
        </div>
        <div className="formula mono">
          L<sub>G</sub> = L<sub>GAN</sub> + 100·L<sub>pixel (weighted BCE)</sub> + 100·L<sub>Dice</sub>
        </div>
      </section>

      <section id="results" className="section">
        <div className="section-head">
          <p className="eyebrow">Results</p>
          <h2>Held-out evaluation after 100 epochs</h2>
          <p className="lead">Trained on CQ500 head CT with expert ICH masks. Recall is prioritised: in triage, a conservative border for a radiologist to review is safer than a missed bleed.</p>
        </div>
        <div className="panel table">
          {ROWS.map(([n, v, note]) => (
            <div className="trow" key={n}>
              <span>{n}</span>
              <div className="bar"><div className="bar-fill" style={{ width: `${v * 100}%` }} /></div>
              <span className="mono">{v.toFixed(4)}</span>
              <span className="muted small hide-sm">{note}</span>
            </div>
          ))}
        </div>
      </section>
    </>
  );
}
