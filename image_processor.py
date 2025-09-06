import os
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from Unet import UNetPlusPlus
import pandas as pd


def load_model():
    model = UNetPlusPlus(in_channels=3, num_classes=1)
    checkpoint_path = os.path.join("best_model8.pth")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model


def process_image(model, image_path):
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load original image
    img = Image.open(image_path)
    if img.mode != 'RGB':
        img = img.convert('RGB')

    # Get original dimensions
    original_width, original_height = img.size
    original_image_np = np.array(img)

    # Create a resized version for model processing
    img_resized = img.resize((512, 512))
    img_t = transform(img_resized).unsqueeze(0)

    with torch.no_grad():
        output = model(img_t)
        mask = torch.sigmoid(output)
        mask = (mask > 0.5).float()

    # Resize mask back to original dimensions
    mask_np = mask.squeeze().cpu().numpy()
    mask_resized = cv2.resize(mask_np, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
    mask_tensor = torch.from_numpy(mask_resized).float()

    # Calculate area in original pixels
    area = (mask_resized > 0).sum().item()
    total_pixels = original_width * original_height
    konfluenz = round((area / total_pixels) * 100, 2)
    kehrwert = round(100 - konfluenz, 2)

    return mask_tensor, area, konfluenz, kehrwert, original_image_np


def draw_colony_outline(original_image: np.ndarray, mask: torch.Tensor):
    binary_mask = (mask.cpu().numpy() > 0).astype(np.uint8)

    # Apply Gaussian blur to smooth the mask
    blurred_mask = cv2.GaussianBlur(binary_mask, (5, 5), 0)

    contours, _ = cv2.findContours(blurred_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    outlined = original_image.copy()

    # Adjust line thickness for smoother and thicker lines
    line_thickness = max(3, int(max(original_image.shape) / 300))  # Increased thickness
    cv2.drawContours(outlined, contours, -1, (0, 255, 0), line_thickness)

    # Draw slightly bigger dots at contour points
    for contour in contours:
        for point in contour:
            x, y = point[0]
            cv2.circle(outlined, (x, y), max(2, line_thickness // 2), (0, 255, 0), -1)

    return outlined, contours


def save_results(output_folder, filename_base, original_img, outlined_img, mask, area, konf, kehr):
    os.makedirs(output_folder, exist_ok=True)

    # Save images
    cv2.imwrite(os.path.join(output_folder, f"{filename_base}_original.png"),
                cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_folder, f"{filename_base}_outlined.png"),
                cv2.cvtColor(outlined_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_folder, f"{filename_base}_mask.png"),
                (mask.cpu().numpy() * 255).astype(np.uint8))

    # Return metrics for Excel export
    return {
        "filename": filename_base,
        "area": area,
        "confluence": konf,
        "background": kehr
    }


def save_results_to_excel(results, output_folder):
    """Save all results to an Excel file with statistics"""
    if not results:
        return

    # Create DataFrame
    df = pd.DataFrame(results)

    # Calculate statistics
    stats = {
        "Statistic": ["Minimum", "Maximum", "Median", "Mean", "Standard Deviation"],
        "Area (px²)": [df["area"].min(), df["area"].max(), df["area"].median(), df["area"].mean(), df["area"].std()],
        "Confluence (%)": [df["confluence"].min(), df["confluence"].max(), df["confluence"].median(),
                           df["confluence"].mean(), df["confluence"].std()],
        "Background (%)": [df["background"].min(), df["background"].max(), df["background"].median(),
                           df["background"].mean(), df["background"].std()]
    }

    stats_df = pd.DataFrame(stats)

    # Save to Excel with two sheets
    excel_path = os.path.join(output_folder, "analysis_results.xlsx")
    with pd.ExcelWriter(excel_path) as writer:
        df.to_excel(writer, sheet_name="Image Results", index=False)
        stats_df.to_excel(writer, sheet_name="Statistics", index=False)

    return excel_path, stats_df