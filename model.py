import torch
import torch.nn as nn

class UNetGenerator(nn.Module):
    """
    Pix2Pix U-Net Generator for 2D Intracranial Hemorrhage (ICH) Segmentation.
    Expects 1-channel CT slice input (1, 256, 256) normalized to [0, 1].
    Outputs 1-channel binary probability mask (1, 256, 256) via Sigmoid.
    """
    def __init__(self):
        super(UNetGenerator, self).__init__()
        
        # --- Downsampling Encoder ---
        # Input: (1, 256, 256) -> Output: (64, 128, 128)
        self.down1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Input: (64, 128, 128) -> Output: (128, 64, 64)
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Input: (128, 64, 64) -> Output: (256, 32, 32)
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Input: (256, 32, 32) -> Output: (512, 16, 16)
        self.down4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # --- Bottleneck ---
        # Input: (512, 16, 16) -> Output: (512, 8, 8)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # --- Upsampling Decoder (with Skip Connections) ---
        # Input: (512, 8, 8) -> Upsampled to (512, 16, 16)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Input: (512 + 512 = 1024, 16, 16) -> Upsampled to (256, 32, 32)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(1024, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        # Input: (256 + 256 = 512, 32, 32) -> Upsampled to (128, 64, 64)
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        # Input: (128 + 128 = 256, 64, 64) -> Upsampled to (64, 128, 128)
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # Final Layer: Input (64 + 64 = 128, 128, 128) -> Upsampled to (1, 256, 256)
        self.final_layer = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        
        # Bottleneck
        b = self.bottleneck(d4)
        
        # Decoder with Skip Connections
        u1 = self.up1(b)
        u2 = self.up2(torch.cat([u1, d4], dim=1))
        u3 = self.up3(torch.cat([u2, d3], dim=1))
        u4 = self.up4(torch.cat([u3, d2], dim=1))
        
        out = self.final_layer(torch.cat([u4, d1], dim=1))
        return out


class PatchDiscriminator(nn.Module):
    """
    PatchGAN 70x70 receptive field Discriminator.
    Evaluates pairs: CT scan (1 channel) + Mask (1 channel) = 2 channels.
    Outputs a 31x31 spatial decision grid for 256x256 inputs.
    """
    def __init__(self):
        super(PatchDiscriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Stride 1 produces 31x31 grid
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, ct, mask):
        x = torch.cat([ct, mask], dim=1)
        return self.model(x)