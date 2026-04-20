import os
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from load_final import (
    ACDCDataset,
    preprocess_slice_train,   
    preprocess_slice_test,    
)
print("=" * 60)
print("PyTorch version:", torch.__version__)
print("CUDA available: ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Name:       ", torch.cuda.get_device_name(0))
    device = torch.device("cuda")
else:
    print("Running on CPU")
    device = torch.device("cpu")
print(f"Using device:    {device}")
print("=" * 60)
TRAIN_PATH = r"D:\ACDC\training"
TEST_PATH  = r"D:\ACDC\testing"
train_dataset = ACDCDataset(TRAIN_PATH)
test_dataset  = ACDCDataset(TEST_PATH)
train_loader  = DataLoader(train_dataset, batch_size=1, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=1)
print("Training volumes:", len(train_dataset))
print("Testing  volumes:", len(test_dataset))
RESULTS_FILE = "results.txt"
if os.path.exists(RESULTS_FILE):
    os.remove(RESULTS_FILE)
with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("U-Net Training Results\n")
    f.write("Pipeline: ROI z-score → Log-Gabor\n")
    f.write("=" * 60 + "\n")
    f.write(f"PyTorch:  {torch.__version__}\n")
    f.write(f"CUDA:     {torch.cuda.is_available()}\n")
    if torch.cuda.is_available():
        f.write(f"GPU:      {torch.cuda.get_device_name(0)}\n")
    f.write(f"Device:   {device}\n")
    f.write(f"Train:    {len(train_dataset)} volumes\n")
    f.write(f"Test:     {len(test_dataset)} volumes\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"{'Epoch':>5}  {'Loss':>10}  {'RV Dice':>8}  "
            f"{'MYO Dice':>9}  {'LV Dice':>8}  {'Mean Dice':>10}\n")
    f.write("-" * 60 + "\n")
class encoder_block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2, 2)
    def forward(self, x):
        s = self.conv(x)
        return s, self.pool(s)
class decoder_block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.up   = nn.ConvTranspose2d(i, o, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(o * 2, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1),
            nn.InstanceNorm2d(o),
            nn.ReLU(inplace=True),
        )
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:])
        return self.conv(torch.cat([x, skip], dim=1))
class Unet_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = encoder_block(1,   64)
        self.e2 = encoder_block(64,  128)
        self.e3 = encoder_block(128, 256)
        self.e4 = encoder_block(256, 512)
        self.b = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.d1 = decoder_block(1024, 512)
        self.d2 = decoder_block(512,  256)
        self.d3 = decoder_block(256,  128)
        self.d4 = decoder_block(128,   64)
        self.out = nn.Conv2d(64, 4, 1)
    def forward(self, x):
        s1, p1 = self.e1(x)
        s2, p2 = self.e2(p1)
        s3, p3 = self.e3(p2)
        s4, p4 = self.e4(p3)
        b  = self.b(p4)
        d1 = self.d1(b,  s4)
        d2 = self.d2(d1, s3)
        d3 = self.d3(d2, s2)
        d4 = self.d4(d3, s1)
        return self.out(d4)
class DiceLoss(nn.Module):
    def forward(self, logits, targets):
        probs  = torch.softmax(logits, dim=1)
        onehot = F.one_hot(targets, logits.shape[1]
                           ).permute(0, 3, 1, 2).float()
        dims          = (0, 2, 3)
        intersection  = (probs * onehot).sum(dims)
        union         = probs.sum(dims) + onehot.sum(dims)
        dice_per_class = (2.0 * intersection) / (union + 1e-6)
        loss = 1.0 - dice_per_class[1:].mean()
        return loss, dice_per_class
ce_loss   = nn.CrossEntropyLoss()
dice_loss = DiceLoss()
def loss_fn(logits, targets):
    d_loss, d_scores = dice_loss(logits, targets)
    c_loss           = ce_loss(logits, targets)
    return 0.3 * c_loss + 0.7 * d_loss, d_scores
if __name__ == "__main__":
    model     = Unet_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    EPOCHS    = 70
    for epoch in range(EPOCHS):
        model.train()
        total_loss      = 0.0
        epoch_rv_dice   = []
        epoch_myo_dice  = []
        epoch_lv_dice   = []
        for img, mask in train_loader:
            img  = img.squeeze(0).numpy()    
            mask = mask.squeeze(0)           
            for s in range(img.shape[2]):
                slice_img  = img[:, :, s]
                mask_slice = mask[:, :, s].numpy().astype(np.int32)
                slice_img = preprocess_slice_train(slice_img, mask_slice)
                x = (torch.tensor(slice_img).float()
                         .unsqueeze(0).unsqueeze(0).to(device))   
                y = mask[:, :, s].long().unsqueeze(0).to(device)  
                optimizer.zero_grad()
                pred = model(x)
                if pred.shape[-2:] != y.shape[-2:]:
                    pred = F.interpolate(pred, size=y.shape[-2:],
                                         mode="bilinear", align_corners=False)
                loss, d_scores = loss_fn(pred, y)
                loss.backward()
                optimizer.step()
                total_loss     += loss.item()
                epoch_rv_dice  .append(d_scores[1].item())
                epoch_myo_dice .append(d_scores[2].item())
                epoch_lv_dice  .append(d_scores[3].item())
        avg_rv         = float(np.mean(epoch_rv_dice))
        avg_myo        = float(np.mean(epoch_myo_dice))
        avg_lv         = float(np.mean(epoch_lv_dice))
        avg_mean_dice  = (avg_rv + avg_myo + avg_lv) / 3.0
        print(f"Epoch {epoch+1:3d}/{EPOCHS}  |  "
              f"Loss: {total_loss:.4f}  |  "
              f"RV: {avg_rv:.4f}  MYO: {avg_myo:.4f}  LV: {avg_lv:.4f}  |  "
              f"Mean Dice: {avg_mean_dice:.4f}")
        with open(RESULTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{epoch+1:5d}  {total_loss:10.4f}  "
                    f"{avg_rv:8.4f}  {avg_myo:9.4f}  "
                    f"{avg_lv:8.4f}  {avg_mean_dice:10.4f}\n")
    torch.save(model.state_dict(), "unet_final.pth")
    print("\nModel saved → unet_final.pth")
    with open(RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write("\nModel saved → unet_final.pth\n")
        f.write("=" * 60 + "\n\n")
    model.eval()
    correct = 0
    total   = 0
    test_rv_dice  = []
    test_myo_dice = []
    test_lv_dice  = []
    with torch.no_grad():
        for img, mask in test_loader:
            img  = img.numpy()[0]    
            mask = mask.numpy()[0]   
            for s in range(img.shape[2]):
                slice_img = img[:, :, s]
                slice_img = preprocess_slice_test(slice_img)
                x = (torch.tensor(slice_img).float()
                         .unsqueeze(0).unsqueeze(0).to(device))
                pred = model(x)
                gt = mask[:, :, s]
                if pred.shape[-2:] != gt.shape:
                    pred = F.interpolate(pred, size=gt.shape)
                pred_np  = pred.argmax(1).cpu().numpy()[0]
                correct += int(np.sum(pred_np == gt))
                total   += int(gt.size)
                _, d_scores = dice_loss(pred,
                                        torch.tensor(gt).long()
                                            .unsqueeze(0).to(device))
                test_rv_dice .append(d_scores[1].item())
                test_myo_dice.append(d_scores[2].item())
                test_lv_dice .append(d_scores[3].item())
    pixel_acc  = correct / total
    t_rv       = float(np.mean(test_rv_dice))
    t_myo      = float(np.mean(test_myo_dice))
    t_lv       = float(np.mean(test_lv_dice))
    t_mean     = (t_rv + t_myo + t_lv) / 3.0
    print(f"\nTest Pixel Accuracy : {pixel_acc:.4f}")
    print(f"Test Dice — RV      : {t_rv:.4f}")
    print(f"Test Dice — MYO     : {t_myo:.4f}")
    print(f"Test Dice — LV      : {t_lv:.4f}")
    print(f"Test Dice — Mean    : {t_mean:.4f}")
    with open(RESULTS_FILE, "a", encoding="utf-8") as f:
        f.write("Test Results\n")
        f.write("-" * 40 + "\n")
        f.write(f"Pixel Accuracy : {pixel_acc:.4f}\n")
        f.write(f"Dice RV        : {t_rv:.4f}\n")
        f.write(f"Dice MYO       : {t_myo:.4f}\n")
        f.write(f"Dice LV        : {t_lv:.4f}\n")
        f.write(f"Dice Mean      : {t_mean:.4f}\n")
        f.write(f"Correct px     : {correct}\n")
        f.write(f"Total px       : {total}\n")
    print(f"\nResults saved → {RESULTS_FILE}")
    img_vol, mask_vol = test_dataset[0]
    slice_img = img_vol[:, :, 0]
    slice_img = preprocess_slice_test(slice_img)
    x = (torch.tensor(slice_img).float()
             .unsqueeze(0).unsqueeze(0).to(device))
    with torch.no_grad():
        pred = model(x)
    pred = torch.argmax(pred, 1).cpu().numpy()[0]
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Input MRI (preprocessed)")
    plt.imshow(slice_img, cmap="gray")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(mask_vol[:, :, 0], cmap="jet", vmin=0, vmax=3)
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.title("Model Prediction")
    plt.imshow(pred, cmap="jet", vmin=0, vmax=3)
    plt.axis("off")
    plt.suptitle("Test set — first volume, slice 0", fontsize=10)
    plt.tight_layout()
    plt.show()