# 🚗 Real-Time Traffic Sign Detection System (YOLOv8 + Flask)

An end-to-end computer vision web application designed for Advanced Driver Assistance Systems (ADAS). Powered by a fine-tuned **YOLOv8s** deep learning model, the system detects and classifies **18 distinct traffic sign categories** (speed limits, hazard warnings, stop signs, traffic signals, etc.) in real time with high spatial accuracy.

### 🌟 Key Highlights
* **Deep Learning Model:** YOLOv8s fine-tuned on 4,200+ roadside images.
* **Performance:** Achieves **93.8% mAP@50** and **93.6% Precision** across 18 classes.
* **Web Dashboard:** Interactive Flask & Jinja2 web application for image and live video stream inference.
* **Database Integration:** MySQL backend for user authentication and session handling.
* **Tech Stack:** Python, PyTorch, Ultralytics YOLOv8, OpenCV, Flask, MySQL, Werkzeug.
