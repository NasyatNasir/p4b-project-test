import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model_utils import device_for_run, load_checkpoint
from train import extract


def main():
    parser = argparse.ArgumentParser(description="Evaluate ResNet50 features plus SVM on the held-out test split.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default="outputs/resnet50_svm.joblib")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    device = device_for_run()
    model, svm, classes, size = load_checkpoint(args.checkpoint, device)
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = datasets.ImageFolder(Path(args.data) / "test", transform=tf)
    if ds.classes != classes:
        raise SystemExit(f"Test class folders {ds.classes} do not match saved model classes {classes}.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    features, actual = extract(model, loader, device)
    predicted = svm.predict(features)
    print(classification_report(actual, predicted, labels=list(range(len(classes))), target_names=classes, zero_division=0, digits=4))
    Path("outputs").mkdir(exist_ok=True)
    cm = confusion_matrix(actual, predicted, labels=list(range(len(classes))))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", xticks_rotation=45, values_format="d")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=160)
    print("Saved outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
