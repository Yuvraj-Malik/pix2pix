import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from PIL import Image

# Import our custom engine and fuel
from model import UNetGenerator
from dataset import CQ500Dataset, DATASET_PATH

# ==========================================
# STEP 1: Setup and Load the Brain
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Loading GAN on {device}...")

# Initialize Generator
netG = UNetGenerator().to(device)

# Load the trained weights
try:
    netG.load_state_dict(torch.load("generator_weights.pth", map_location=device), strict=True)
    print("Successfully loaded 'generator_weights.pth'")
except FileNotFoundError:
    print("Could not find 'generator_weights.pth'! Please make sure the weights file is in the root directory.")
    exit(1)

# Set to evaluation mode
netG.eval()

# ==========================================
# STEP 2: Load Test Data (CQ500 Dataset or Fallback Samples)
# ==========================================
using_dataset = os.path.exists(DATASET_PATH) and os.path.isdir(DATASET_PATH)

if using_dataset:
    print(f"Loading patients from CQ500 dataset at: {DATASET_PATH}...")
    dataset = CQ500Dataset(DATASET_PATH)
    test_loader = DataLoader(dataset, batch_size=3, shuffle=True)
    real_ct, real_mask = next(iter(test_loader))
    real_ct = real_ct.to(device)
    real_mask = real_mask.to(device)
else:
    print(f"Dataset path '{DATASET_PATH}' not found. Loading pre-generated clinical sample cases from samples/...")
    samples = ['sample_case_1', 'sample_case_2', 'sample_case_3']
    ct_list = []
    mask_list = []
    for s in samples:
        ct_p = os.path.join('samples', f'{s}.png')
        gt_p = os.path.join('samples', f'{s}_gt.png')
        if os.path.exists(ct_p) and os.path.exists(gt_p):
            ct_img = Image.open(ct_p).convert('L').resize((256, 256))
            gt_img = Image.open(gt_p).convert('L').resize((256, 256))
            ct_arr = np.array(ct_img, dtype=np.float32) / 255.0
            gt_arr = (np.array(gt_img, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
            ct_list.append(torch.from_numpy(ct_arr).unsqueeze(0))
            mask_list.append(torch.from_numpy(gt_arr).unsqueeze(0))
    if ct_list:
        real_ct = torch.stack(ct_list).to(device)
        real_mask = torch.stack(mask_list).to(device)
    else:
        print("No sample images found in samples/. Creating random test batch.")
        real_ct = torch.rand((3, 1, 256, 256), device=device)
        real_mask = (torch.rand((3, 1, 256, 256), device=device) > 0.95).float()

# ==========================================
# STEP 3: Ask the AI to Generate Fake Masks!
# ==========================================
print("AI is generating masks...")
with torch.no_grad():
    fake_mask = netG(real_ct)

# ==========================================
# STEP 4: The Visual Dashboard
# ==========================================
print("Generating Dashboard...")

real_ct_np = real_ct.cpu().numpy()
real_mask_np = real_mask.cpu().numpy()
fake_mask_np = fake_mask.cpu().numpy()

num_cases = min(3, real_ct_np.shape[0])
fig, axes = plt.subplots(num_cases, 3, figsize=(12, 4 * num_cases))
if num_cases == 1:
    axes = np.expand_dims(axes, 0)

fig.suptitle("Pix2Pix GAN: AI Intracranial Hemorrhage Generation", fontsize=16)

for i in range(num_cases):
    # 1. Raw CT Scan
    axes[i, 0].imshow(real_ct_np[i, 0], cmap='bone')
    axes[i, 0].set_title(f"Patient {i+1} - Raw CT Scan")
    axes[i, 0].axis('off')
    
    # 2. Ground Truth
    axes[i, 1].imshow(real_mask_np[i, 0], cmap='inferno')
    axes[i, 1].set_title("Ground Truth (Real Mask)")
    axes[i, 1].axis('off')
    
    # 3. AI Generated Fake Mask
    ai_drawing = (fake_mask_np[i, 0] > 0.5).astype(float)
    axes[i, 2].imshow(ai_drawing, cmap='inferno')
    axes[i, 2].set_title("AI Generated Fake Mask", color='green')
    axes[i, 2].axis('off')

plt.tight_layout()
output_img = "Evaluate_pix2pix.png"
plt.savefig(output_img, bbox_inches='tight', dpi=150)
print(f"Evaluation dashboard saved to '{output_img}'")
plt.close(fig)