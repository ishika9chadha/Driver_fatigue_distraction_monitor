from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify
import cv2
import os
import time
import atexit
import threading
from pathlib import Path
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from driver_safety.config import load_config
from driver_safety.core.models import DriverState, FramePacket
from driver_safety.io.overlay import draw_overlay
from driver_safety.vision.pipeline import DriverSafetyPipeline

from dm_core.alarm import Alarm

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

app = Flask(__name__)
app.secret_key = 'drivion_secret_key'

DEFAULT_YAML = BASE_DIR / "configs" / "default.yaml"
ds_cfg = load_config(DEFAULT_YAML if DEFAULT_YAML.exists() else None)

pipeline = DriverSafetyPipeline(ds_cfg)
alarm = Alarm(enabled=True, voice=True)

camera_lock = threading.Lock()
state_lock = threading.Lock()
current_state = {"pred": 0, "text": "Safe Driving"}


def _cleanup():
    try:
        alarm.reset()
        alarm.close()
    except Exception:
        pass
    for attr in ("face_detector", "object_detector"):
        comp = getattr(pipeline, attr, None)
        if comp is not None and hasattr(comp, "close"):
            try:
                comp.close()
            except Exception:
                pass


atexit.register(_cleanup)


def _map_processed_to_pred(processed) -> tuple[int, str, list[str]]:
    reasons: list[str] = []
    for ev in processed.events:
        if ev.message and ev.message not in reasons:
            reasons.append(ev.message)

    state = processed.state
    if state in (DriverState.EYES_CLOSED, DriverState.DROWSY, DriverState.YAWNING):
        label = reasons[0] if reasons else state.value.replace("_", " ").upper()
        if not reasons:
            reasons.append(
                "Eyes closed" if state == DriverState.EYES_CLOSED else (
                    "Yawn" if state == DriverState.YAWNING else "Fatigue"
                )
            )
        return 1, label, reasons

    if state in (DriverState.DISTRACTED, DriverState.PHONE_USE):
        label = reasons[0] if reasons else state.value.replace("_", " ").upper()
        if not reasons:
            reasons.append("Phone in use" if state == DriverState.PHONE_USE else "Eyes off road")
        return 2, label, reasons

    return 0, "Safe Driving", []


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/monitor')
def monitor():
    return render_template('monitor.html')


@app.route('/status_api')
def status_api():
    with state_lock:
        snapshot = dict(current_state)
    return jsonify(snapshot)


@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    name = request.form.get('name')
    sender_email = request.form.get('email')
    message_body = request.form.get('message')

    receiver_email = "ishikachadha098@gmail.com"
    smtp_server = "smtp.gmail.com"
    smtp_port = 587

    # Securely fetch credentials (hidden from GitHub)
    my_gmail = (os.getenv("MAIL_USERNAME") or "").strip()
    app_password = (os.getenv("MAIL_PASSWORD") or "").replace(" ", "").strip()

    try:
        if not my_gmail or not app_password:
            raise ValueError("MAIL_USERNAME or MAIL_PASSWORD is missing in .env")

        msg = MIMEMultipart()
        msg['From'] = my_gmail
        msg['To'] = receiver_email
        msg['Subject'] = f"New Feedback from {name} via Drivion"

        email_content = f"Name: {name}\nEmail: {sender_email}\n\nMessage:\n{message_body}"
        msg.attach(MIMEText(email_content, 'plain'))

        sent = False
        errors = []

        for mode in ("ssl_465", "tls_587"):
            try:
                if mode == "ssl_465":
                    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
                        server.login(my_gmail, app_password)
                        server.sendmail(my_gmail, receiver_email, msg.as_string())
                else:
                    with smtplib.SMTP(smtp_server, smtp_port, timeout=15) as server:
                        server.ehlo()
                        server.starttls()
                        server.ehlo()
                        server.login(my_gmail, app_password)
                        server.sendmail(my_gmail, receiver_email, msg.as_string())
                sent = True
                break
            except Exception as err:
                errors.append(f"{mode}: {type(err).__name__}: {err}")

        if not sent:
            raise RuntimeError(" | ".join(errors))

        flash('Thank you! Your feedback has been successfully emailed.')
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        with open(BASE_DIR / "feedback_submissions.txt", "a", encoding="utf-8") as f:
            f.write(f"Name: {name}\nEmail: {sender_email}\nMessage: {message_body}\n{'-'*40}\n")
        flash('Thank you! Your feedback has been saved.')
    return redirect(url_for('index') + '#feedback')


def _open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def gen_frames():
    global current_state

    if not camera_lock.acquire(blocking=False):
        return

    cap = _open_camera()
    t0 = time.monotonic()
    frame_index = 0
    skip_n = 3

    worker_lock = threading.Lock()
    stop_worker = threading.Event()
    latest_packet: FramePacket | None = None
    latest_processed = None

    def _infer_loop():
        nonlocal latest_packet, latest_processed
        while not stop_worker.is_set():
            pkt = None
            with worker_lock:
                if latest_packet is not None:
                    pkt = latest_packet
                    latest_packet = None

            if pkt is None:
                time.sleep(0.005)
                continue

            res = pipeline.process_frame(pkt)
            with worker_lock:
                latest_processed = res

    worker = threading.Thread(target=_infer_loop, daemon=True)
    worker.start()

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.01)
                continue

            t = time.monotonic() - t0
            packet = FramePacket(
                frame=frame,
                timestamp=t,
                frame_index=frame_index,
                source_id="webcam",
            )

            if frame_index % skip_n == 0:
                with worker_lock:
                    latest_packet = packet
            frame_index += 1

            with worker_lock:
                proc = latest_processed

            if proc is not None:
                pred, status_text, alert_reasons = _map_processed_to_pred(proc)
                is_urgent = proc.state in (
                    DriverState.DROWSY,
                    DriverState.EYES_CLOSED,
                    DriverState.PHONE_USE,
                )
                yawns_flag = 1 if proc.state == DriverState.YAWNING else 0

                if pred == 0:
                    alarm.update([], t, urgent=False, yawns=0)
                else:
                    alarm.update(alert_reasons, t, urgent=is_urgent, yawns=yawns_flag)

                with state_lock:
                    current_state = {"pred": pred, "text": status_text}

                proc.packet = packet
                output_frame = draw_overlay(proc)
            else:
                output_frame = frame

            ok, buffer = cv2.imencode(
                '.jpg',
                output_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 75],
            )
            if not ok:
                continue

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
            )
    finally:
        stop_worker.set()
        worker.join(timeout=1.0)
        alarm.reset()
        cap.release()
        camera_lock.release()


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=False, port=5000, threaded=True)