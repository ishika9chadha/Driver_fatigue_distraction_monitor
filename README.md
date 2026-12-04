# Drivion – Driver Fatigue and Distraction Monitor 🚗

Drivion is a Python and Flask-based web application that monitors a driver in real time using a webcam. It helps identify signs of drowsiness, yawning, distraction, and mobile phone usage while driving.

The system continuously checks the driver's face and surroundings and provides visual and audio alerts whenever it detects potentially unsafe driving behaviour.

## 📌 Problem Statement

Many road accidents happen because drivers feel sleepy, become tired, lose focus, or use their mobile phones while driving.

Sometimes, drivers do not realise that they are getting sleepy or distracted until it becomes dangerous. Checking the driver's condition only after a certain time is not enough. A monitoring system should continuously observe the driver and provide quick warnings.

Also, a system that takes too much time to process video or frequently freezes cannot be very useful for real-time monitoring.

## 💡 Our Solution – Drivion

To address this problem, we developed **Drivion**, a web-based driver monitoring system using Python, Flask, OpenCV, MediaPipe, and ONNX Runtime.

It uses the webcam to monitor the driver and checks for different signs of unsafe driving behaviour. The system displays the live camera feed in a web browser, shows visual indicators on the screen, updates the driver's current status, and provides audio alerts when a possible risk is detected.

## ⚙️ How Does Drivion Work?

When a user opens the live monitoring page, the system follows these steps:

### 1. Camera Capture
The application accesses the computer's webcam and continuously captures video frames. On Windows, it can use `CAP_DSHOW` to help access the camera.

### 2. Face and Fatigue Detection
Drivion uses MediaPipe Face Landmarker (`face_landmarker.task`) through the `DriverSafetyPipeline` to track the driver's facial movements.

It checks for:
- Eye closure or signs of sleepiness.
- Frequent or prolonged eye closure.
- Yawning.
- Distraction or looking away from the road.

### 3. Mobile Phone and Object Detection
The system uses ONNX Runtime with object detection models such as `driver-objects.onnx` and `yolo11s.onnx`.

These models help identify objects in the camera frame, including mobile phones, which may indicate distracted driving.

### 4. Background Processing for Smooth Video
Video processing runs in a separate background worker thread. This helps prevent the live video feed from getting stuck while the system performs detection.

The application also skips or drops older frames when needed so that it can display more recent frames and keep the video feed responsive.

### 5. Live Monitoring and Visual Indicators
The system displays the processed camera feed with visual guides, including:
- Facial landmarks.
- Object detection boxes.
- Indicator bars.

The `draw_overlay` function is used to draw these visual elements on the video frame.

The `/status_api` endpoint provides the latest driving status, such as:
- Safe Driving
- Fatigue Warning
- Eye Closure Warning
- Yawning Warning
- Phone Detection Alert
- Distraction Alert

### 6. Audio Alerts and Warnings
Whenever the system detects potentially unsafe behaviour, it triggers an alarm to warn the driver.

The alert system helps the driver become aware of their condition and pay attention to the road.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Backend and web application |
| OpenCV | Webcam access and video processing |
| MediaPipe | Face landmark detection and facial movement tracking |
| ONNX Runtime | Running object detection models |
| NumPy | Numerical operations and array processing |
| PyYAML | Reading configuration files |
| Pygame | Playing audio alerts |
| HTML, CSS, JavaScript | Website interface and browser-side functionality |
| Gmail SMTP | Sending feedback emails |

## 🚀 How to Install and Run the Project

Follow these steps to run Drivion on your local computer.

### Step 1: Get the Project Code

Clone the GitHub repository or download the project folder.

Open the project folder named `Driver_fatigue_distraction_monitor` in VS Code or any other code editor.

Open the terminal inside the project folder.

### Step 2: Create a Virtual Environment

A virtual environment helps keep the project's Python packages separate from other Python projects.

Run the following commands in PowerShell:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Required Packages

Install the Python libraries required to run the Flask application, access the webcam, process video frames, detect faces and objects, and play audio alerts.

Run:

```powershell
pip install flask opencv-python mediapipe numpy pyyaml typer rich python-dotenv pygame onnxruntime
```

**Note:** If you face a MediaPipe version issue, such as `mp.solutions` not being available or a particular version not being found, try installing a compatible `0.10.x` version that is available for your Python version.

Also, make sure there are no old or incompatible `mp.solutions` calls conflicting with the `DriverSafetyPipeline` implementation.

### Step 4: Run the Application

After completing the setup, run the following command in the terminal:

```powershell
python drivion_app.py
```

You can now access the Drivion application and start testing the live monitoring system.

## 🔮 Future Improvements

Although Drivion currently supports real-time driver monitoring, there are several areas where it can be improved further.

Some planned improvements include:

- **Faster Detection:** Improve CPU and GPU processing so that detection becomes faster and smoother, especially on low-performance laptops.

- **Better Detection Accuracy:** Improve mobile phone and distraction detection in low-light conditions and at different camera angles.

- **Session History and Analytics:** Add detailed session logs and driver activity reports to help users understand and analyse their monitoring results.

## Project Information

**Project Name:** Drivion – Driver Fatigue and Distraction Monitor

**Project Type:** College Project

**Project Domain:** Computer Vision and Driver Safety

**Technologies:** Python, Flask, OpenCV, MediaPipe, ONNX Runtime

Drivion was developed as a college project with the aim of building a simple real-time driver monitoring system that can identify signs of fatigue and distraction and provide timely warnings to encourage safer driving.

---

**Drivion – Making Every Drive Safer! 🚗**