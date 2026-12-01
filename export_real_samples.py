"""
Export real CQ500 CT slices (+ ground-truth masks) as demo samples for the web app.

The model was trained on real, HU-windowed CT. The synthetic phantoms made by
create_samples.py do NOT look like real CT, so the model can't segment them.
Run this once on your machine (where the dataset lives) to replace them:

    python export_real_samples.py --dataset "D:/path/to/CQ500" --count 4

It uses exactly the same preprocessing as dataset.py, writes
samples/<id>.png, samples/<id>_gt.png and samples/manifest.json,
and prints the Dice score of each exported slice so you can pick good ones.
"""
import os, json, argparse
import numpy as np
import nibabel as nib
import torch
from PIL import Image
from model import UNetGenerator


def window(ct_slice):
    ct_slice = np.clip(ct_slice, -100, 200)
    ct_slice = (ct_slice - ct_slice.min()) / (ct_slice.max() - ct_slice.min() + 1e-8)
    return (ct_slice * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--count", type=int, default=4, help="hemorrhage-positive slices to export")
    ap.add_argument("--negatives", type=int, default=1, help="hemorrhage-free slices to export")
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    net = UNetGenerator()
    net.load_state_dict(torch.load("generator_weights.pth", map_location="cpu"))
    net.eval()

    candidates = []
    for patient in sorted(os.listdir(args.dataset)):
        p = os.path.join(args.dataset, patient)
        ct_path = os.path.join(p, "CT.nii")
        mask_path = os.path.join(p, "ICH_mask.nii", "ICH_mask.nii")
        if not (os.path.exists(ct_path) and os.path.exists(mask_path)):
            continue
        ct = nib.load(ct_path).get_fdata()
        mk = nib.load(mask_path).get_fdata()
        areas = [(mk[:, :, z] > 0).sum() for z in range(mk.shape[2])]
        z_pos = int(np.argmax(areas))
        ct_img = Image.fromarray(window(np.rot90(ct[:, :, z_pos]))).resize((256, 256), Image.BILINEAR)
        gt_img = Image.fromarray(((np.rot90(mk[:, :, z_pos]) > 0) * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
        x = torch.from_numpy(np.array(ct_img, np.float32) / 255.0)[None, None]
        with torch.no_grad():
            pred = (net(x)[0, 0].numpy() > 0.5)
        gt = np.array(gt_img) > 127
        dice = 2 * (pred & gt).sum() / (pred.sum() + gt.sum() + 1e-8)
        candidates.append((dice, patient, ct_img, gt_img, ct, mk))
        print(f"{patient}: slice {z_pos}, bleed px {gt.sum()}, dice {dice:.3f}")

    candidates.sort(key=lambda c: -c[0])
    manifest = []
    for i, (dice, patient, ct_img, gt_img, ct, mk) in enumerate(candidates[: args.count]):
        sid = f"case_{i + 1}"
        ct_img.save(os.path.join(args.out, f"{sid}.png"))
        gt_img.save(os.path.join(args.out, f"{sid}_gt.png"))
        manifest.append({"id": sid, "name": f"{patient}", "description": "Hemorrhage-positive slice from CQ500 with expert mask.", "type": "positive"})

    # Negative slices: an axial slice with no mask pixels from the top candidates
    for j, (_, patient, _, _, ct, mk) in enumerate(candidates[: args.negatives]):
        empty = [z for z in range(mk.shape[2]) if mk[:, :, z].max() == 0 and 0.35 < z / mk.shape[2] < 0.75]
        if not empty:
            continue
        z = empty[len(empty) // 2]
        sid = f"negative_{j + 1}"
        Image.fromarray(window(np.rot90(ct[:, :, z]))).resize((256, 256), Image.BILINEAR).save(os.path.join(args.out, f"{sid}.png"))
        Image.fromarray(np.zeros((256, 256), np.uint8)).save(os.path.join(args.out, f"{sid}_gt.png"))
        manifest.append({"id": sid, "name": f"{patient} (no bleed)", "description": "Hemorrhage-free slice, used as a negative control.", "type": "negative"})

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {len(manifest)} samples + manifest.json to {args.out}/")


if __name__ == "__main__":
    main()
