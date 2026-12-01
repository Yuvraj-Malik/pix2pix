// When the UI and API are served from the same origin (Docker / Flask), leave VITE_API_URL empty.
// When the UI is hosted separately (e.g. Vercel), set VITE_API_URL to the backend URL.
export const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');
export const apiUrl = (path) => (path?.startsWith('http') || path?.startsWith('data:') ? path : `${API_BASE}${path}`);

export const REPO_URL = 'https://github.com/Yuvraj-Malik/pix2pix';
export const AUTHOR_URL = 'https://yuvrajm.dev';

export const BENCHMARK = {
  dice: 0.7225,
  iou: 0.5656,
  precision: 0.6584,
  sensitivity: 0.8005,
  specificity: 0.8701,
};
