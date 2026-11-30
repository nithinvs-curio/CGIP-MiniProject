import cv2
import numpy as np
import streamlit as st
from PIL import Image


cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)


if face_cascade.empty():
    raise RuntimeError(f"Could not load face cascade: {cascade_path}")

st.set_page_config(page_title="Image Enhancement & Color Generation", layout="wide")
st.title("Image Enhancement & Color Generation")
st.caption("Upload an image, enhance it, apply color effects, or detect faces.")


def make_sample_image(width=640, height=420):
    """Create a colorful test image when no upload is provided."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (35, 45, 65)  # RGB

    cv2.circle(image, (width // 2, height // 2), 110, (40, 170, 240), -1)
    cv2.rectangle(image, (35, 35), (190, 150), (220, 90, 100), -1)
    cv2.putText(
        image, "CGIP", (width // 2 - 75, height - 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3
    )
    return image


def enhance_image(image, clip_limit, gamma, sharpen):
    """Apply CLAHE, gamma correction, and unsharp masking to an RGB image."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(8, 8),
    )
    lightness = clahe.apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2RGB)

    gamma = max(float(gamma), 0.01)
    lut = np.array([
        np.clip(((i / 255.0) ** (1.0 / gamma)) * 255, 0, 255)
        for i in range(256)
    ], dtype=np.uint8)
    enhanced = cv2.LUT(enhanced, lut)

    if sharpen > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.8)
        enhanced = cv2.addWeighted(
            enhanced, 1.0 + float(sharpen),
            blurred, -float(sharpen), 0
        )

    return enhanced


def adjust_hsv(image, hue_shift, saturation):
    """Adjust hue and saturation; OpenCV hue values range from 0 to 179."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def apply_pseudocolor(image, palette_name):
    """Apply an OpenCV color map to an image's grayscale intensity."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    maps = {
        "Turbo": cv2.COLORMAP_TURBO,
        "Inferno": cv2.COLORMAP_INFERNO,
        "Ocean": cv2.COLORMAP_OCEAN,
        "Bone": cv2.COLORMAP_BONE,
    }
    colored_bgr = cv2.applyColorMap(gray, maps[palette_name])
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def posterize(image, levels):
    """Reduce the number of available values per color channel."""
    levels = max(2, int(levels))
    step = 255 / (levels - 1)
    return np.clip(np.round(image / step) * step, 0, 255).astype(np.uint8)


def apply_geometric_transform(image, angle, tx, ty, scale):
    """Rotate, translate, and scale an RGB image."""
    height, width = image.shape[:2]
    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def detect_faces(image):
    """Detect frontal faces and merge overlapping detections."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.15,       # Larger steps reduce duplicate detections
    minNeighbors=7,         # Higher value filters weak false positives
    minSize=(60, 60),       # Ignore small regions
    flags=cv2.CASCADE_SCALE_IMAGE
    )

    if face_cascade.empty():
        raise RuntimeError("OpenCV could not load its face-detection model.")

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=7)

    # Merge overlapping boxes. OpenCV expects [x, y, width, height].
    boxes = [[int(x), int(y), int(w), int(h)] for x, y, w, h in faces]
    kept = cv2.dnn.NMSBoxes(
        boxes,
        [1.0] * len(boxes),
        score_threshold=0.0,
        nms_threshold=0.35,
    )

    result = image.copy()
    count = 0

    if len(kept) > 0:
        for index in np.array(kept).flatten():
            x, y, w, h = boxes[index]
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 3)
            count += 1

    return result, count
        


# Input image
upload = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
)

if upload:
    try:
        image = np.array(Image.open(upload).convert("RGB"))
    except Exception as exc:
        st.error(f"Could not read that image: {exc}")
        st.stop()
else:
    st.info("Upload a photo, or try the built-in test pattern.")
    image = make_sample_image()

# Sidebar controls
st.sidebar.header("Enhancement")

if st.sidebar.button("Reset enhancement"):
    st.session_state["clip_limit"] = 2.0
    st.session_state["gamma"] = 1.0
    st.session_state["sharpen"] = 0.0

clip_limit = st.sidebar.slider(
    "CLAHE contrast", 1.0, 6.0, 2.0, 0.1, key="clip_limit"
)
gamma = st.sidebar.slider(
    "Gamma", 0.2, 3.0, 1.0, 0.1, key="gamma"
)
sharpen = st.sidebar.slider(
    "Sharpening", 0.0, 2.5, 0.0, 0.1, key="sharpen"
)

st.sidebar.header("Color")

if st.sidebar.button("Reset color"):
    st.session_state["hue_shift"] = 0
    st.session_state["saturation"] = 1.0
    st.session_state["effect"] = "None"
    st.session_state["posterize_levels"] = 6

hue_shift = st.sidebar.slider("Hue shift", 0, 179, 0, key="hue_shift")
saturation = st.sidebar.slider(
    "Saturation", 0.0, 2.5, 1.0, 0.1, key="saturation"
)
effect = st.sidebar.selectbox(
    "Color effect",
    ["None", "Turbo", "Inferno", "Ocean", "Bone", "Posterize"],
    key="effect",
)
posterize_levels = st.sidebar.slider(
    "Posterize levels", 2, 16, 6, key="posterize_levels"
)

st.sidebar.header("Geometric operations")

if st.sidebar.button("Reset geometric operations"):
    st.session_state["angle"] = 0
    st.session_state["tx"] = 0
    st.session_state["ty"] = 0
    st.session_state["scale"] = 1.0

angle = st.sidebar.slider(
    "Rotation (degrees)", -180, 180, 0, key="angle"
)
tx = st.sidebar.slider(
    "Horizontal translation", -200, 200, 0, key="tx"
)
ty = st.sidebar.slider(
    "Vertical translation", -200, 200, 0, key="ty"
)
scale = st.sidebar.slider(
    "Scaling", 0.1, 2.0, 1.0, 0.1, key="scale"
)


# Process image
processed = enhance_image(image, clip_limit, gamma, sharpen)
processed = adjust_hsv(processed, hue_shift, saturation)

if effect in ["Turbo", "Inferno", "Ocean", "Bone"]:
    processed = apply_pseudocolor(processed, effect)
elif effect == "Posterize":
    processed = posterize(processed, posterize_levels)

# Apply geometric operations
processed = apply_geometric_transform(processed, angle, tx, ty, scale)

# Face detection
if st.sidebar.button("Detect faces"):
    try:
        face_result, face_count = detect_faces(image)
        st.subheader("Face detection")
        if face_count:
            st.success(f"Detected {face_count} face(s).")
        else:
            st.info("No faces detected. Try a clear, front-facing photo with good lighting.")
        st.image(face_result, caption="Face detection result")
    except Exception as exc:
        st.error(f"Face detection failed: {exc}")

# Image comparison
st.subheader("Image comparison")
left, right = st.columns(2)
left.image(image, caption=f"Original — {image.shape[1]} × {image.shape[0]}", use_container_width=True)
right.image(processed, caption="Processed", use_container_width=True)

# Download button
success, encoded = cv2.imencode(
    ".png",
    cv2.cvtColor(processed, cv2.COLOR_RGB2BGR),
)
if success:
    st.download_button(
        "Download processed image",
        data=encoded.tobytes(),
        file_name="processed_image.png",
        mime="image/png",
    )