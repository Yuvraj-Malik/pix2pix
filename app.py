import os
import io
import time
import base64
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from model import UNetGenerator

# ==========================================
# 1. SETUP & MODEL INITIALIZATION
# ==========================================
BASE_DIR_ = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(BASE_DIR_, 'frontend', 'dist')
# static_folder=None: the SPA is served by the catch-all route at the bottom
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB upload cap (NIfTI volumes)
# Allow a separately hosted frontend (e.g. Vercel) to call the API
CORS(app, resources={r"/api/*": {"origins": os.environ.get("ALLOWED_ORIGINS", "*").split(",")}})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "generator_weights.pth")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"[*] Initializing Pix2Pix GAN Server on device: {device}")

if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Model weights file not found at: {WEIGHTS_PATH}")

# Instantiate Generator and load trained weights
netG = UNetGenerator().to(device)
try:
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    netG.load_state_dict(state_dict, strict=True)
    netG.eval()
    print(f"[+] Successfully loaded trained weights from '{WEIGHTS_PATH}' (strict=True)")
except Exception as e:
    print(f"[!] Error loading weights: {e}")
    raise e

# Warmup run to avoid cold start latency
with torch.no_grad():
    dummy = torch.zeros((1, 1, 256, 256), device=device)
    _ = netG(dummy)
print("[+] Model warmup completed and ready for inference.")

# ==========================================
# 2. HELPER FUNCTIONS FOR VISUALIZATION
# ==========================================
def fig_to_base64_png(fig):
    """Converts a Matplotlib figure to a base64 encoded PNG data URI."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"

def array_to_base64_png(arr, cmap=None):
    """Converts a 2D or 3D NumPy array directly to base64 PNG data URI."""
    buf = io.BytesIO()
    if cmap:
        plt.imsave(buf, arr, cmap=cmap, format='png')
    else:
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        img.save(buf, format='png')
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"

def create_color_overlay(ct_gray, mask, color=(255, 50, 50), alpha=0.55):
    """
    Overlays predicted hemorrhage in vivid red onto grayscale CT scan.
    ct_gray: [0, 1] float (256, 256)
    mask: {0, 1} binary (256, 256)
    """
    ct_u8 = np.clip(ct_gray * 255.0, 0, 255).astype(np.uint8)
    # 3-channel RGB image
    rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32)
    
    # Highlight mask region
    bleed_indices = mask > 0
    if np.any(bleed_indices):
        color_layer = np.array(color, dtype=np.float32)
        rgb[bleed_indices] = (1.0 - alpha) * rgb[bleed_indices] + alpha * color_layer
        
        # Add a bright yellow/red border around the bleed for enhanced radiological visibility
        import cv2
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (255, 230, 0), 1)

    return np.clip(rgb, 0, 255).astype(np.uint8)

def create_rgb_error_map(gt, pred, ct_gray):
    """
    Creates an RGB error matrix map as detailed in README:
    🟩 Green [0, 255, 70] = True Positives (AI correctly caught bleed)
    🔴 Red [255, 45, 45]   = False Positives (Conservative boundary / over-segmentation)
    🔵 Blue [40, 140, 255] = False Negatives (Missed bleed)
    Dimmed grayscale background for anatomical reference.
    """
    ct_dimmed = np.clip(ct_gray * 100.0, 0, 100).astype(np.uint8)
    rgb = np.stack([ct_dimmed, ct_dimmed, ct_dimmed], axis=-1).astype(np.float32)

    tp = (gt == 1) & (pred == 1)
    fp = (gt == 0) & (pred == 1)
    fn = (gt == 1) & (pred == 0)

    rgb[tp] = [0, 230, 80]     # True Positive: Green
    rgb[fp] = [245, 45, 45]    # False Positive: Red
    rgb[fn] = [40, 140, 255]   # False Negative: Blue

    return np.clip(rgb, 0, 255).astype(np.uint8)

def preprocess_ct_image(img_pil):
    """
    Prepares raw CT slice to match model input requirements:
    1-channel grayscale, 256x256, normalized to [0, 1].
    """
    # Handle 16-bit / 32-bit PNGs (common for CT exports) by min-max scaling first
    if img_pil.mode in ('I', 'I;16', 'I;16B', 'F'):
        a = np.array(img_pil, dtype=np.float32)
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        img_pil = Image.fromarray((a * 255).astype(np.uint8))
    # Convert to grayscale
    img_gray = img_pil.convert('L')
    # Resize to exact model input dimensions
    img_resized = img_gray.resize((256, 256), Image.Resampling.BILINEAR)
    # Convert to float numpy array [0, 1]
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    return arr

# ==========================================
# NIfTI (.nii / .nii.gz) SUPPORT
# ==========================================
def is_nifti(filename):
    n = (filename or '').lower()
    return n.endswith('.nii') or n.endswith('.nii.gz')

def load_nifti_volume(file_storage):
    """Reads an uploaded .nii / .nii.gz into a 3D float array (H, W, Z)."""
    import gzip
    import nibabel as nib
    raw = file_storage.read()
    if raw[:2] == b'\x1f\x8b':  # gzip magic
        raw = gzip.decompress(raw)
    vol = np.asanyarray(nib.Nifti1Image.from_bytes(raw).dataobj).astype(np.float32)
    vol = np.squeeze(vol)
    if vol.ndim == 2:
        vol = vol[:, :, None]
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D CT volume, got shape {vol.shape}")
    return vol

def window_slice_to_pil(ct_slice):
    """Same preprocessing as training (dataset.py): rot90, HU window [-100, 200], min-max to 8-bit."""
    s = np.rot90(ct_slice)
    s = np.clip(s, -100, 200)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return Image.fromarray((s * 255).astype(np.uint8))

def mask_slice_to_pil(mask_slice):
    m = (np.rot90(mask_slice) > 0).astype(np.uint8) * 255
    return Image.fromarray(m)

def pick_nifti_slice(ct_vol, mask_vol=None, requested=None):
    """
    Chooses the axial slice to analyse:
      1. an explicit slice index, if the user sent one
      2. else, with a ground-truth mask, the slice with the largest bleed area
      3. else, the slice where the model predicts the largest bleed
    """
    z_count = ct_vol.shape[2]
    if requested is not None and str(requested).strip() != '':
        return int(min(max(int(requested), 0), z_count - 1)), 'requested'
    if mask_vol is not None and mask_vol.shape[2] == z_count and mask_vol.max() > 0:
        areas = (mask_vol > 0).reshape(-1, z_count).sum(axis=0)
        return int(np.argmax(areas)), 'largest ground-truth bleed'
    areas = np.zeros(z_count, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, z_count, 4):  # small chunks keep memory low on free hosting tiers
            zs = range(start, min(start + 4, z_count))
            batch = np.stack([preprocess_ct_image(window_slice_to_pil(ct_vol[:, :, z])) for z in zs])
            probs = netG(torch.from_numpy(batch).unsqueeze(1).to(device)).cpu().numpy()
            areas[start:start + len(batch)] = (probs > 0.5).reshape(len(batch), -1).sum(axis=1)
    return int(np.argmax(areas)), 'largest predicted bleed'

# ==========================================
# 3. API ROUTES
# ==========================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify backend status and model readiness."""
    return jsonify({
        "status": "healthy",
        "service": "Pix2Pix ICH Segmentation API",
        "model": "Pix2Pix UNetGenerator (Epoch 100, Frozen)",
        "weights_file": os.path.basename(WEIGHTS_PATH),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "input_resolution": "256x256",
        "timestamp": time.time()
    })

DEFAULT_SAMPLES = [
    {"id": "sample_case_1", "name": "Parenchymal ICH", "description": "Hyperdense intraparenchymal bleed with ventricles visible.", "type": "positive"},
    {"id": "sample_case_2", "name": "Subdural Hematoma", "description": "Crescent-shaped extra-axial bleed along the convexity.", "type": "positive"},
    {"id": "sample_case_3", "name": "No Hemorrhage", "description": "Negative control slice with no acute bleed.", "type": "negative"},
]

@app.route('/api/samples', methods=['GET'])
def list_samples():
    """Returns metadata for pre-configured clinical sample CT slices."""
    manifest = os.path.join(SAMPLES_DIR, "manifest.json")
    if os.path.exists(manifest):
        import json
        with open(manifest, encoding="utf-8") as f:
            samples = json.load(f)
    else:
        samples = DEFAULT_SAMPLES
    for smp in samples:
        smp.setdefault("image_url", f"/api/samples/{smp['id']}.png")
        gt_path = os.path.join(SAMPLES_DIR, f"{smp['id']}_gt.png")
        smp.setdefault("gt_url", f"/api/samples/{smp['id']}_gt.png" if os.path.exists(gt_path) else None)
    return jsonify(samples)

@app.route('/api/samples/<filename>', methods=['GET'])
def serve_sample(filename):
    """Serves sample image files directly."""
    return send_from_directory(SAMPLES_DIR, filename)

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Main inference endpoint.
    Accepts:
      - Multipart/form-data: 'file' (CT scan), optional 'ground_truth' (mask), optional 'threshold' (float)
      - Or JSON: { 'sample_id': 'sample_case_1', 'threshold': 0.5 }
    """
    start_time = time.time()

    try:
        ct_pil = None
        gt_pil = None
        nifti_info = None
        threshold = 0.5

        # Check if requested as a sample case
        if request.is_json and 'sample_id' in request.json:
            sample_id = os.path.basename(str(request.json['sample_id']))
            sample_ct_path = os.path.join(SAMPLES_DIR, f"{sample_id}.png")
            sample_gt_path = os.path.join(SAMPLES_DIR, f"{sample_id}_gt.png")
            if not os.path.exists(sample_ct_path):
                return jsonify({"error": f"Sample case '{sample_id}' not found."}), 404
            ct_pil = Image.open(sample_ct_path)
            if os.path.exists(sample_gt_path):
                gt_pil = Image.open(sample_gt_path)
            threshold = float(request.json.get('threshold', 0.5))
            sample_id = os.path.basename(sample_id)

        # Check multipart form-data upload
        elif 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No file selected."}), 400
            gt_file = request.files.get('ground_truth')
            if gt_file is not None and gt_file.filename == '':
                gt_file = None

            if is_nifti(file.filename):
                ct_vol = load_nifti_volume(file)
                mask_vol = None
                if gt_file is not None:
                    if not is_nifti(gt_file.filename):
                        return jsonify({"error": "For a NIfTI CT, the ground-truth mask must also be .nii / .nii.gz."}), 400
                    mask_vol = load_nifti_volume(gt_file)
                    if mask_vol.shape != ct_vol.shape:
                        return jsonify({"error": f"Mask shape {mask_vol.shape} does not match CT shape {ct_vol.shape}."}), 400
                z, reason = pick_nifti_slice(ct_vol, mask_vol, request.form.get('slice'))
                ct_pil = window_slice_to_pil(ct_vol[:, :, z])
                if mask_vol is not None:
                    gt_pil = mask_slice_to_pil(mask_vol[:, :, z])
                nifti_info = {"slice_index": z, "num_slices": int(ct_vol.shape[2]), "selection": reason}
            else:
                ct_pil = Image.open(file.stream)
                if gt_file is not None:
                    gt_pil = Image.open(gt_file.stream)


            threshold = float(request.form.get('threshold', 0.5))

        elif 'sample_id' in request.form:
            sample_id = os.path.basename(str(request.form.get('sample_id')))
            sample_ct_path = os.path.join(SAMPLES_DIR, f"{sample_id}.png")
            sample_gt_path = os.path.join(SAMPLES_DIR, f"{sample_id}_gt.png")
            if not os.path.exists(sample_ct_path):
                return jsonify({"error": f"Sample case '{sample_id}' not found."}), 404
            ct_pil = Image.open(sample_ct_path)
            if os.path.exists(sample_gt_path):
                gt_pil = Image.open(sample_gt_path)
            threshold = float(request.form.get('threshold', 0.5))

        else:
            return jsonify({"error": "No CT image file or sample_id provided."}), 400

        threshold = min(max(threshold, 0.05), 0.95)
        input_size = list(ct_pil.size)

        # --- 1. Preprocess CT Scan ---
        ct_norm = preprocess_ct_image(ct_pil)
        ct_tensor = torch.from_numpy(ct_norm).unsqueeze(0).unsqueeze(0).to(device)

        # --- 2. Model Forward Pass ---
        with torch.no_grad():
            output_tensor = netG(ct_tensor)

        # Probability map from Sigmoid output [0, 1]
        prob_map = output_tensor.squeeze().cpu().numpy()
        binary_pred = (prob_map > threshold).astype(np.uint8)

        # --- 3. Process Ground Truth (if provided) ---
        has_ground_truth = False
        gt_binary = None
        metrics = {}

        if gt_pil is not None:
            has_ground_truth = True
            gt_gray = gt_pil.convert('L').resize((256, 256), Image.Resampling.NEAREST)
            gt_arr = np.array(gt_gray, dtype=np.float32) / 255.0
            gt_binary = (gt_arr > 0.5).astype(np.uint8)

            # Calculate slice-specific confusion matrix
            tp = int(((gt_binary == 1) & (binary_pred == 1)).sum())
            fp = int(((gt_binary == 0) & (binary_pred == 1)).sum())
            fn = int(((gt_binary == 1) & (binary_pred == 0)).sum())
            tn = int(((gt_binary == 0) & (binary_pred == 0)).sum())

            eps = 1e-8
            slice_dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
            slice_iou = tp / (tp + fp + fn + eps)
            slice_precision = tp / (tp + fp + eps)
            slice_recall = tp / (tp + fn + eps)
            slice_specificity = tn / (tn + fp + eps)

            metrics = {
                "dice": float(slice_dice),
                "iou": float(slice_iou),
                "precision": float(slice_precision),
                "sensitivity": float(slice_recall),
                "specificity": float(slice_specificity),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "source": "slice"
            }
        else:
            # Report the final frozen training benchmark metrics from master evaluation
            metrics = {
                "source": "benchmark",
                "dice": 0.7225,
                "iou": 0.5656,
                "precision": 0.6584,
                "sensitivity": 0.8005,
                "specificity": 0.8701
            }

        # --- 4. Clinical Volumetric Metrics ---
        bleed_pixel_count = int(binary_pred.sum())
        total_pixels = 256 * 256
        bleed_area_pct = round((bleed_pixel_count / total_pixels) * 100.0, 3)
        # Clinical slice approximation: ~0.00125 mL per 256x256 pixel at standard head CT resolution
        est_volume_ml = round(bleed_pixel_count * 0.00125, 3)
        is_detected = bleed_pixel_count > 15

        if is_detected:
            confidence = float(prob_map[binary_pred == 1].mean())
        else:
            confidence = float((1.0 - prob_map).mean())

        # --- 5. Generate Visual Outputs ---
        raw_b64 = array_to_base64_png(ct_norm)                              # model input, grayscale
        pred_b64 = array_to_base64_png((binary_pred * 255).astype(np.uint8))  # binary mask
        prob_b64 = array_to_base64_png(prob_map, cmap='inferno')           # probability heatmap
        overlay_b64 = array_to_base64_png(create_color_overlay(ct_norm, binary_pred))

        gt_b64 = None
        error_map_b64 = None
        if has_ground_truth and gt_binary is not None:
            gt_b64 = array_to_base64_png((gt_binary * 255).astype(np.uint8))
            error_map_b64 = array_to_base64_png(create_rgb_error_map(gt_binary, binary_pred, ct_norm))

        elapsed_ms = int((time.time() - start_time) * 1000)

        return jsonify({
            "success": True,
            "images": {
                "raw_input": raw_b64,
                "predicted_mask": pred_b64,
                "overlay": overlay_b64,
                "probability": prob_b64,
                "error_map": error_map_b64,
                "ground_truth": gt_b64
            },
            "metrics": metrics,
            "clinical": {
                "detected": is_detected,
                "pixel_count": bleed_pixel_count,
                "area_percentage": bleed_area_pct,
                "estimated_volume_ml": est_volume_ml,
                "confidence": round(confidence, 4),
                "threshold_used": threshold
            },
            "meta": {
                "model_name": "Pix2Pix GAN (Epoch 100, Frozen)",
                "device": str(device),
                "runtime_ms": elapsed_ms,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "has_ground_truth": has_ground_truth,
                "input_size": input_size,
                "nifti": nifti_info
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.errorhandler(413)
def too_large(_e):
    return jsonify({"success": False, "error": "File too large (max 20 MB)."}), 413

# ==========================================
# 4. SERVE THE BUILT REACT APP (single-service deployment)
# ==========================================
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if path.startswith('api/'):
        return jsonify({"error": "Not found"}), 404
    full = os.path.join(DIST_DIR, path)
    if path and os.path.isfile(full):
        return send_from_directory(DIST_DIR, path)
    if os.path.exists(os.path.join(DIST_DIR, 'index.html')):
        return send_from_directory(DIST_DIR, 'index.html')
    return jsonify({"message": "API is running. Build the frontend with `npm run build` in /frontend."})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"[*] Starting Pix2Pix Backend Server on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
