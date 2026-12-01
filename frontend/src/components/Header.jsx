import Github from './GithubIcon';
import { REPO_URL } from '../lib/api';

export default function Header({ backendInfo, checking }) {
  const online = !!backendInfo;
  return (
    <header className="nav">
      <div className="nav-inner">
        <a href="#top" className="brand" aria-label="HemoSeg home">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
            <ellipse cx="16" cy="16" rx="10" ry="12" fill="none" stroke="currentColor" strokeWidth="2" />
            <ellipse cx="19.5" cy="12.5" rx="3.6" ry="3" fill="var(--bleed)" />
          </svg>
          <span>HemoSeg</span>
        </a>
        <nav className="nav-links" aria-label="Sections">
          <a href="#demo">Demo</a>
          <a href="#method">Method</a>
          <a href="#results">Results</a>
        </nav>
        <div className="nav-right">
          <span className={`status ${online ? 'ok' : checking ? 'wait' : 'down'}`} title={online ? `Model loaded on ${backendInfo.device}` : 'Backend not reachable'}>
            <i />
            {online ? `Model online · ${backendInfo.device.toUpperCase()}` : checking ? 'Connecting…' : 'Model offline'}
          </span>
          <a className="icon-btn" href={REPO_URL} target="_blank" rel="noreferrer" aria-label="Source on GitHub">
            <Github size={18} />
          </a>
        </div>
      </div>
    </header>
  );
}
