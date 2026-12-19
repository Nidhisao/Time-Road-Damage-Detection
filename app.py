
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from ultralytics import YOLO
import os
import shutil
import uuid
import cv2
import base64

app = FastAPI(title="Road Damage Detection API")

# Load trained segmentation model
model = YOLO("best.pt")


def calculate_severity(mask_area, total_mask_pixels):
    percentage = (mask_area / total_mask_pixels) * 100

    if percentage < 1:
        return "Minor"
    elif percentage < 5:
        return "Moderate"
    else:
        return "Severe"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png", "image/jpg"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload JPG or PNG image"
        )

    os.makedirs("uploads", exist_ok=True)

    filename = str(uuid.uuid4()) + ".jpg"
    image_path = os.path.join("uploads", filename)

    try:
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Run segmentation prediction
        results = model.predict(
            source=image_path,
            conf=0.25,
            imgsz=640
        )

        result = results[0]
        detections = []

        height, width = result.orig_shape

        # Extract segmentation detections
        if result.masks is not None:

            for i, mask in enumerate(result.masks.data):

                mask_area = int(mask.sum().item())

                total_mask_pixels = (
                    mask.shape[0] * mask.shape[1]
                )

                class_id = int(result.boxes.cls[i])
                class_name = model.names[class_id]

                severity = calculate_severity(
                    mask_area,
                    total_mask_pixels
                )

                detections.append({
                    "damage_type": class_name,
                    "mask_area": mask_area,
                    "severity": severity
                })

        # Generate annotated image with segmentation masks
        annotated_image = result.plot()

        # Convert annotated image to JPEG
        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            raise HTTPException(
                status_code=500,
                detail="Image processing failed"
            )

        # Convert image to Base64
        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        # Return complete API response
        return {
            "status": "success",
            "total_detections": len(detections),
            "image_width": width,
            "image_height": height,
            "detections": detections,
            "annotated_image": (
                "data:image/jpeg;base64," + image_base64
            )
        }

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

        await file.close()
