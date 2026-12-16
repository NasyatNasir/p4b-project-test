import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

from model_utils import device_for_run, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Generate a Grad-CAM overlay for one X-ray image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="outputs/best_model.pth")
    parser.add_argument("--output", default="outputs/gradcam.png")
    args = parser.parse_args()
    device = device_for_run()
    model, classes, size = load_checkpoint(args.checkpoint, device)
    image = Image.open(args.image).convert("RGB").resize((size, size))
    rgb = np.asarray(image).astype(np.float32) / 255.0
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    tensor = tf(image).unsqueeze(0).to(device)
    target_layers = [model.layer4[-1]]
    with GradCAM(model=model, target_layers=target_layers) as cam:
        heatmap = cam(input_tensor=tensor)[0]
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
    with torch.no_grad():
        probs = model(tensor).softmax(dim=1)[0]
    idx = int(probs.argmax())
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(args.output)
    print(f"Prediction: {classes[idx]} ({probs[idx].item():.1%})")
    print(f"Grad-CAM saved: {args.output}")


if __name__ == "__main__":
    main()
