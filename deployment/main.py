from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import io
from PIL import Image
import numpy as np
import cv2
import base64

app = FastAPI(title="Civic Issue Detector API")

# --- 1. LOAD MODELS ---
print("Loading models...")
civic_model = None
water_model = None

try:
    civic_model = YOLO("models/civic.pt")
    print(" Civic Model loaded!")
except Exception as e:
    print(f" Error loading Civic Model: {e}")

try:
    water_model = YOLO("models/water.pt")
    print(" Water Model loaded!")
except Exception as e:
    print(f" Water Model not found (skipping): {e}")


@app.get("/")
def home():
    return {"message": "Civic Eye API is running. POST to /detect for JSON results."}


@app.post("/detect")
async def detect_issues(file: UploadFile = File(...)):
    # 1. Read Image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    res_plotted = None
    
    # List to store the text data for your frontend
    detections_data = []

    # 2. RUN CIVIC MODEL
    if civic_model:
        # Run detection at LOW confidence to catch everything first
        results = civic_model(image, conf=0.10, verbose=False)
        result = results[0]
        
        # FILTERING LOGIC
        valid_indices = []
        
        if result.boxes:
            for i, box in enumerate(result.boxes):
                class_id = int(box.cls[0])
                conf = round(float(box.conf[0]), 2)
                name = result.names[class_id].lower()
                
                is_valid = False

                # --- RULE 1: POTHOLES ---
                # Potholes are hard to see, so we accept low confidence
                if "pothole" in name and conf >= 0.10:
                    is_valid = True
                
                # --- RULE 2: GARBAGE ---
                # Garbage is usually clearer. We require higher confidence 
                # to avoid detecting people/scooters as trash.
                elif ("garbage" in name or "trash" in name or "waste" in name) and conf >= 0.25:
                    is_valid = True

                # If it passed our rules, save it
                if is_valid:
                    valid_indices.append(i)
                    # Add to JSON list for Frontend
                    detections_data.append({
                        "issue": name.capitalize(), # e.g. "Pothole"
                        "confidence": conf          # e.g. 0.35
                    })

        # Apply the filter to the boxes
        if valid_indices:
            result.boxes = result.boxes[valid_indices]
        else:
            result.boxes = result.boxes[[]] # Empty if nothing found

        # Plot the valid boxes
        res_plotted = result.plot(conf=True, labels=True)
        
    else:
        # Fallback if model missing
        res_plotted = np.array(image)

    # 3. RUN WATER MODEL (If available)
    if water_model:
        try:
            water_results = water_model(res_plotted, verbose=False)
            if water_results[0].boxes:
                # If water found, add to JSON list
                detections_data.append({"issue": "Waterlogging", "confidence": "High"})
                # Draw on top of previous image
                res_plotted = water_results[0].plot(conf=True, labels=True, img=res_plotted)
        except Exception as e:
            print(f"Skipping water model: {e}")

    # 4. ENCODE IMAGE TO BASE64
    # We convert the OpenCV image (BGR) to a Base64 string
    _, buffer = cv2.imencode('.jpg', res_plotted)
    base64_image = base64.b64encode(buffer).decode('utf-8')
    
    # 5. RETURN JSON RESPONSE
    return JSONResponse(content={
        "status": "success",
        "count": len(detections_data),
        "detections": detections_data,                      # List of issues found
        "image_base64": f"data:image/jpeg;base64,{base64_image}" # The image to display
    })
