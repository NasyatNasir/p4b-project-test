import argparse
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from model_utils import build_feature_extractor, device_for_run, save_checkpoint


def extract(model, loader, device):
    features, labels_all = [], []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Extracting ResNet50 features"):
            features.append(model(images.to(device)).cpu().numpy())
            labels_all.append(labels.numpy())
    return np.concatenate(features), np.concatenate(labels_all)


def main():
    parser = argparse.ArgumentParser(description="Train an SVM on pretrained ResNet50 image features.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = Path(args.data)
    if not (root / "train").is_dir() or not (root / "validation").is_dir():
        raise SystemExit("Expected data/train and data/validation folders. See README.md.")
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    train_ds = datasets.ImageFolder(root / "train", transform=tf)
    val_ds = datasets.ImageFolder(root / "validation", transform=tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit(f"Class folders differ: train={train_ds.classes}; validation={val_ds.classes}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("Training and validation folders must contain images.")
    device = device_for_run()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    extractor = build_feature_extractor(pretrained=True).to(device).eval()
    for param in extractor.parameters():
        param.requires_grad = False
    train_x, train_y = extract(extractor, train_loader, device)
    val_x, val_y = extract(extractor, val_loader, device)
    svm = SVC(kernel=args.kernel, class_weight="balanced", random_state=args.seed)
    svm.fit(train_x, train_y)
    print(f"Device: {device}; classes: {train_ds.classes}; train images: {len(train_ds)}; validation images: {len(val_ds)}")
    print(f"Validation accuracy (for review only): {accuracy_score(val_y, svm.predict(val_x)):.4f}")
    save_checkpoint("outputs/resnet50_svm.joblib", extractor, svm, train_ds.classes)
    print("Saved outputs/resnet50_svm.joblib and outputs/resnet50_svm.pt")


if __name__ == "__main__":
    main()
