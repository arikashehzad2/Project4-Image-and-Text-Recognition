import cv2
import numpy as np

PROTO = "MobileNetSSD_deploy.prototxt"
WEIGHTS = "mobilenet_iter_73000.caffemodel"
IMAGE_PATH = "car.jpg"

net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)
img = cv2.imread(IMAGE_PATH)

if img is None:
    print("[-] Image failed to load entirely.")
    exit()

print(f"[#] Loaded Image Shape: {img.shape}")
print(f"[#] Pixel Range: Min={img.min()}, Max={img.max()}")

# Generate the blob
blob = cv2.dnn.blobFromImage(img, 0.007843, (300, 300), (127.5, 127.5, 127.5), swapRB=True)
print(f"[#] Processed Blob Shape: {blob.shape}")
print(f"[#] Blob Value Range: Min={blob.min():.4f}, Max={blob.max():.4f}")

net.setInput(blob)
detections = net.forward()

# Check if there is ANY non-zero slot anywhere in the 100 evaluation positions
non_zero_confidences = []
for i in range(detections.shape[2]):
    conf = detections[0, 0, i, 2]
    if conf > 0.0:
        non_zero_confidences.append((i, int(detections[0, 0, i, 1]), conf))

if non_zero_confidences:
    print(f"[+] Found active slots: {non_zero_confidences[:3]}")
else:
    print("[-] Critical: The entire 100-slot detection matrix is perfectly zeroed out.")