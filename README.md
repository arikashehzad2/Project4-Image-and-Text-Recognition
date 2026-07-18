# Visual Intelligence Pipeline - Live Object Detection Web App

A lightweight, server-side web application built with Flask and OpenCV. The application ingests user-uploaded images through a web interface, routes them through a pre-trained MobileNet-SSD deep learning model, filters bounding box coordinates based on a strict milestone criteria, and dynamically renders the analyzed image back to the user interface.

## System Features
* **File Integrity Validation:** Automatically logs model file existence and precise size metrics in megabytes upon server initialization.
* **In-Memory Model Caching:** Pre-loads the Caffe deep learning network once at startup to ensure sub-second inference passes.
* **Real-Time Threshold Logging:** Outputs raw prediction data to the terminal for any object crossing a 10% baseline, allowing for deep visibility into the model's confidence logic.
* **Base64 Inline Rendering:** Avoids filling up server storage with dirty cache files by encoding the processed image matrices straight to Base64 strings for instant front-end updates.

---

## Pipeline Architecture & Parameters

The pipeline applies a deterministic multi-step data flow on every uploaded image frame:

1. **Stream Decoding:** Ingests raw binary file chunks from the HTTP request payload and safely reconstructs them into an OpenCV BGR image matrix (`cv2.imdecode`).
2. **4D Blob Construction:** Normalizes and resizes the image matrix to meet the model's exact expected inputs:
   * **Target Dimensions:** `300x300` pixels
   * **Scale Factor:** $0.007843$ ($\frac{1}{127.5}$)
   * **Mean Subtraction:** `(127.5, 127.5, 127.5)` to ground pixel values around zero.
3. **The 80% Confidence Gate:** Implements a strict `0.80` confidence filter parameter. Bounding boxes are only constructed if the mathematical certainty matches or exceeds this threshold.
4. **Coordinate Mapping & Clamping:** Scales normalized fractional outputs back to true pixel dimensions based on the source image shape, clamping box corners to the image boundaries to prevent rendering faults.

---

## Prerequisites & Directory Structure

Ensure your project folder contains the target deep learning weights and architecture definitions:

```text
├── MobileNetSSD_deploy.prototxt      # Network architecture definition file
├── mobilenet_iter_73000.caffemodel   # Pre-trained Caffe model weights
├── app.py                            # Flask backend application logic
└── templates/
    └── index.html                    # Web front-end template interface
