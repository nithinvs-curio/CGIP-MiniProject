# Image Enhancement & Color Generation

An interactive image-processing application built with **Python**, **Streamlit**, and **OpenCV**. Upload an image, take a webcam snapshot, or use the built-in sample pattern, then experiment with enhancement and color-generation techniques.

## Features

- **Image input**
  - Upload JPG, JPEG, or PNG images
  - Capture an image using your webcam
  - Generate a built-in test pattern
- **Image enhancement**
  - CLAHE contrast enhancement on the LAB lightness channel
  - Gamma correction
  - Unsharp-mask sharpening
- **Color processing**
  - HSV hue and saturation adjustments
  - False-color maps: Turbo, Inferno, Ocean, and Bone
  - Posterization
  - K-means dominant color palette extraction
  - Optional recoloring using the extracted palette
- **Preview and export**
  - Compare the original and processed images side by side
  - View dominant-color HEX/RGB values and pixel shares
  - Download the processed image as a PNG
  - Reset controls to their default settings

## Requirements

- Python 3.9 or later
- Dependencies listed in `requirements.txt`

Install them with:

```bash
pip install -r requirements.txt
