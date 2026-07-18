import os
import cv2
import numpy as np
import base64
from flask import Flask, request, render_template

app = Flask(__name__)

# Model File Constants
PROTO = "MobileNetSSD_deploy.prototxt"
WEIGHTS = "mobilenet_iter_73000.caffemodel"

print("\n--- FILE EXISTENCE & SIZE CHECK ---")
for file_path in [PROTO, WEIGHTS]:
    if os.path.exists(file_path):
        size_bytes = os.path.getsize(file_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"[✓] Found: '{file_path}' | Size: {size_mb:.2f} MB ({size_bytes} bytes)")
    else:
        print(f"[X] MISSING: '{file_path}' cannot be found in: {os.getcwd()}")
print("-----------------------------------\n")

CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

print("[...] Pre-loading Caffe Network into memory...")
try:
    net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
    print("[+] Network loaded successfully!")
except Exception as e:
    print(f"[-] CRITICAL ERROR loading network: {e}")

@app.route("/", methods=["GET", "POST"])
def index():
    processed_image_b64 = None
    
    if request.method == "POST":
        if "image" not in request.files:
            return "No image part in the form", 400
            
        file = request.files["image"]
        if file.filename == "":
            return "No selected file", 400

        print(f"\n================ NEW INFERENCE PASS ================")
        
        file.seek(0)
        filestr = file.read()
        npimg = np.frombuffer(filestr, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        
        if img is None:
            print("[-] ERROR: OpenCV could not decode the uploaded image array.")
            return "Invalid image format", 400

        h, w = img.shape[:2]

        # FIXED BLOB: Standardized normalization configuration for Caffe MobileNet
        blob = cv2.dnn.blobFromImage(
    img, 
    scalefactor=0.007843, 
    size=(300, 300), 
    mean=(127.5, 127.5, 127.5), 
    swapRB=False  # Try flipping this toggle
)
        
        net.setInput(blob)
        detections = net.forward()

        # Target milestone project parameters threshold
        threshold = 0.80
        detected_count = 0
        print(f"[DEBUG] Raw Detections Matrix Shape: {detections.shape}")

        print("\n--- RAW MODEL DETECTIONS (Above 10%) ---")
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            class_id = int(detections[0, 0, i, 1])
            
            # Print everything over 10% to see what the model thinks
            if confidence > 0.10:
                class_name = CLASSES[class_id] if class_id < len(CLASSES) else f"Unknown({class_id})"
                print(f"-> Found: {class_name} | Confidence: {confidence * 100:.2f}%")

            if confidence >= threshold:
                detected_count += 1
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w - 1, endX), min(h - 1, endY)

                label = f"{class_name}: {confidence * 100:.1f}%"
                cv2.rectangle(img, (startX, startY), (endX, endY), (74, 222, 128), 2)
                y = startY - 15 if startY - 15 > 15 else startY + 15
                cv2.putText(img, label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (74, 222, 128), 2)
        print("---------------------------------------\n")

        print(f"[+] Total objects passing the threshold: {detected_count}")
        print("====================================================")

        _, buffer = cv2.imencode('.jpg', img)
        processed_image_b64 = base64.b64encode(buffer).decode('utf-8')

    return render_template("index.html", processed_image=processed_image_b64)

if __name__ == "__main__":
    app.run(debug=True, port=5000)