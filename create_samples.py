import os
import numpy as np
from PIL import Image

def generate_sample_cases():
    os.makedirs('samples', exist_ok=True)
    H, W = 256, 256
    y, x = np.mgrid[:H, :W]
    cy, cx = H // 2, W // 2

    # Case 1: Acute Intracranial Hemorrhage (Parenchymal Hematoma)
    mask_outer = ((x - cx)**2 / (96.0**2)) + ((y - cy)**2 / (116.0**2)) <= 1.0
    mask_inner = ((x - cx)**2 / (86.0**2)) + ((y - cy)**2 / (106.0**2)) <= 1.0
    skull = mask_outer & (~mask_inner)
    brain = mask_inner

    # Bleed in right basal ganglia
    bleed_mask = ((x - (cx + 30))**2 / (20.0**2)) + ((y - (cy - 20))**2 / (16.0**2)) <= 1.0
    bleed = bleed_mask & brain

    # Ventricles (hypodense fluid in center)
    v1 = ((x - (cx - 10))**2 / (6.0**2)) + ((y - cy)**2 / (24.0**2)) <= 1.0
    v2 = ((x - (cx + 10))**2 / (6.0**2)) + ((y - cy)**2 / (24.0**2)) <= 1.0
    ventricles = (v1 | v2) & brain

    ct1 = np.zeros((H, W), dtype=np.float32)
    # Parenchyma tissue texture
    texture = 0.02 * np.sin(x * 0.15) * np.cos(y * 0.15)
    ct1[brain] = 0.40 + texture[brain]
    ct1[ventricles] = 0.15  # CSF fluid is dark
    ct1[bleed] = 0.85       # Acute blood is bright/hyperdense
    ct1[skull] = 0.98       # Bone is hyperdense white
    
    img1 = Image.fromarray((np.clip(ct1, 0, 1) * 255).astype(np.uint8))
    img1.save('samples/sample_case_1.png')
    
    # Ground truth for Case 1
    gt1 = np.zeros((H, W), dtype=np.uint8)
    gt1[bleed] = 255
    Image.fromarray(gt1).save('samples/sample_case_1_gt.png')

    # Case 2: Subdural Hematoma (Crescent-shaped bleed along the skull inner margin)
    sdh_outer = ((x - cx)**2 / (86.0**2)) + ((y - cy)**2 / (106.0**2)) <= 1.0
    sdh_inner = ((x - (cx - 8))**2 / (78.0**2)) + ((y - cy)**2 / (98.0**2)) <= 1.0
    sdh_bleed = sdh_outer & (~sdh_inner) & (x > cx) & (y < cy + 60) & (y > cy - 80)
    
    ct2 = np.zeros((H, W), dtype=np.float32)
    ct2[brain] = 0.40 + texture[brain]
    ct2[ventricles] = 0.15
    ct2[sdh_bleed] = 0.88
    ct2[skull] = 0.98

    img2 = Image.fromarray((np.clip(ct2, 0, 1) * 255).astype(np.uint8))
    img2.save('samples/sample_case_2.png')

    gt2 = np.zeros((H, W), dtype=np.uint8)
    gt2[sdh_bleed] = 255
    Image.fromarray(gt2).save('samples/sample_case_2_gt.png')

    # Case 3: Normal Healthy Brain (Negative Control)
    ct3 = np.zeros((H, W), dtype=np.float32)
    ct3[brain] = 0.40 + texture[brain]
    ct3[ventricles] = 0.15
    ct3[skull] = 0.98

    img3 = Image.fromarray((np.clip(ct3, 0, 1) * 255).astype(np.uint8))
    img3.save('samples/sample_case_3.png')

    gt3 = np.zeros((H, W), dtype=np.uint8)
    Image.fromarray(gt3).save('samples/sample_case_3_gt.png')

    print("Sample cases generated successfully in samples/ directory.")

if __name__ == '__main__':
    generate_sample_cases()
