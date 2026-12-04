from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify
import cv2
import numpy as np
import os
import time
import atexit
import threading
import json
import base64
import urllib.request
from pathlib import Path
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

cv2.setNumThreads(1)

from driver_safety.config import load_config
from driver_safety.core.models import DriverState, FramePacket
from driver_safety.io.overlay import draw_overlay
from driver_safety.vision.pipeline import DriverSafetyPipeline

from dm_core.alarm import Alarm

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "drivion_secret_key")

DEFAULT_YAML = BASE_DIR / "configs" / "default.yaml"
cfg_path = DEFAULT_YAML if DEFAULT_YAML.exists() else None
ds_cfg = load_config(cfg_path)

pipeline = DriverSafetyPipeline(ds_cfg)
pipeline_lock = threading.Lock()
alarm = Alarm(enabled=True, voice=True)
alarm_lock = threading.Lock()

camera_lock = threading.Lock()
state_lock = threading.Lock()
current_state = {"pred": 0, "text": "Safe Driving"}


def _cleanup():
    try:
        with alarm_lock:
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


def _trigger_alarm_async(pred: int, alert_reasons: list[str], t: float, is_urgent: bool, yawns_flag: int):
    def _run():
        try:
            with alarm_lock:
                if pred == 0:
                    alarm.update([], t, urgent=False, yawns=0)
                else:
                    alarm.update(alert_reasons, t, urgent=is_urgent, yawns=yawns_flag)
        except Exception as err:
            print(f"[ALARM ERROR] {type(err).__name__}: {err}")

    threading.Thread(target=_run, daemon=True).start()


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


@app.route('/process_frame', methods=['POST'])
def process_frame_api():
    global current_state

    data = request.get_json(silent=True) or {}
    img_b64 = data.get("image", "")
    timestamp = float(data.get("timestamp", 0.0))
    frame_index = int(data.get("frame_index", 0))

    if not img_b64:
        return jsonify({"error": "No image provided"}), 400

    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(img_b64)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image frame"}), 400
    except Exception as err:
        return jsonify({"error": f"Decode failed: {err}"}), 400

    packet = FramePacket(
        frame=frame,
        timestamp=timestamp,
        frame_index=frame_index,
        source_id="browser",
    )

    try:
        with pipeline_lock:
            proc = pipeline.process_frame(packet)
    except Exception as err:
        print(f"[PIPELINE ERROR] {type(err).__name__}: {err}")
        return jsonify({"error": "Pipeline processing failed"}), 500

    pred, status_text, alert_reasons = _map_processed_to_pred(proc)
    is_urgent = proc.state in (
        DriverState.DROWSY,
        DriverState.EYES_CLOSED,
        DriverState.PHONE_USE,
    )
    yawns_flag = 1 if proc.state == DriverState.YAWNING else 0

    _trigger_alarm_async(pred, alert_reasons, timestamp, is_urgent, yawns_flag)

    with state_lock:
        current_state = {"pred": pred, "text": status_text}

    try:
        proc.packet = packet
        with pipeline_lock:
            drawn = draw_overlay(proc)
    except Exception as err:
        print(f"[OVERLAY ERROR] {type(err).__name__}: {err}")
        drawn = frame

    ok, buf = cv2.imencode('.jpg', drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        return jsonify({"error": "Encode failed"}), 500

    out_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify({
        "pred": pred,
        "text": status_text,
        "reasons": alert_reasons,
        "image": f"data:image/jpeg;base64,{out_b64}",
    })


@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    name = (request.form.get('name') or "").strip()
    sender_email = (request.form.get('email') or "").strip()
    message_body = (request.form.get('message') or "").strip()

    receiver_email = "ishikachadha098@gmail.com"
    smtp_server = "smtp.gmail.com"
    smtp_port = 587
    subject = f"New Feedback from {name or 'Anonymous'} via Drivion"
    email_content = (
        f"Name: {name}\n"
        f"Email: {sender_email}\n\n"
        f"Message:\n{message_body}"
    )

    resend_key = (os.getenv("RESEND_API_KEY") or "").strip()
    my_gmail = (os.getenv("MAIL_USERNAME") or "").strip()
    app_password = (os.getenv("MAIL_PASSWORD") or "").replace(" ", "").strip()

    try:
        sent = False
        errors = []

        # 1. Send via HTTPS (port 443) using Resend API when configured
        if resend_key:
            try:
                payload_dict = {
                    "from": "Drivion <onboarding@resend.dev>",
                    "to": [receiver_email],
                    "subject": subject,
                    "text": email_content,
                }
                if sender_email:
                    payload_dict["reply_to"] = sender_email

                req = urllib.request.Request(
                    "https://api.resend.com/emails",
                    data=json.dumps(payload_dict).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {resend_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "DrivionApp/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    if 200 <= resp.status < 300:
                        sent = True
            except Exception as err:
                errors.append(f"https_resend: {type(err).__name__}: {err}")

        # 2. Fallback to Gmail SMTP
        if not sent and my_gmail and app_password:
            msg = MIMEMultipart()
            msg['From'] = my_gmail
            msg['To'] = receiver_email
            if sender_email:
                msg['Reply-To'] = sender_email
            msg['Subject'] = subject
            msg.attach(MIMEText(email_content, 'plain'))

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
            raise RuntimeError(" | ".join(errors) or "No email transport configured in .env")

        flash('Thank you! Your feedback has been successfully emailed.')
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        with open(BASE_DIR / "feedback_submissions.txt", "a", encoding="utf-8") as f:
            f.write(
                f"Name: {name}\n"
                f"Email: {sender_email}\n"
                f"Message: {message_body}\n"
                f"{'-' * 40}\n"
            )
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
        cap.set(cv2.CAP_PROP_FPS, 15)
    return cap


def gen_frames():
    global current_state

    if not camera_lock.acquire(blocking=False):
        return

    cap = _open_camera()
    if not cap.isOpened():
        camera_lock.release()
        return

    t0 = time.monotonic()
    frame_index = 0
    skip_n = 5
    consecutive_read_failures = 0

    worker_lock = threading.Lock()
    stop_worker = threading.Event()
    latest_packet: FramePacket | None = None
    latest_processed = None
    proc_seq = 0
    last_seen_seq = 0

    def _infer_loop():
        nonlocal latest_packet, latest_processed, proc_seq
        while not stop_worker.is_set():
            pkt = None
            with worker_lock:
                if latest_packet is not None:
                    if (time.monotonic() - t0) - latest_packet.timestamp <= 3.0:
                        pkt = latest_packet
                    latest_packet = None

            if pkt is None:
                time.sleep(0.02)
                continue

            try:
                t_start = time.monotonic()
                with pipeline_lock:
                    res = pipeline.process_frame(pkt)
                dt = time.monotonic() - t_start
                print(f"[INFO] process_frame took {dt:.2f}s")
                with worker_lock:
                    latest_processed = res
                    proc_seq += 1
                time.sleep(0.05)
            except Exception as err:
                print(f"[PIPELINE ERROR] {type(err).__name__}: {err}")
                time.sleep(0.1)

    worker = threading.Thread(target=_infer_loop, daemon=True)
    worker.start()

    try:
        while not stop_worker.is_set():
            loop_start = time.monotonic()
            success, frame = cap.read()
            if not success or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures >= 30:
                    cap.release()
                    time.sleep(0.2)
                    cap = _open_camera()
                    consecutive_read_failures = 0
                time.sleep(0.03)
                continue

            consecutive_read_failures = 0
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
                curr_seq = proc_seq

            if proc is not None:
                if curr_seq != last_seen_seq:
                    last_seen_seq = curr_seq
                    pred, status_text, alert_reasons = _map_processed_to_pred(proc)
                    is_urgent = proc.state in (
                        DriverState.DROWSY,
                        DriverState.EYES_CLOSED,
                        DriverState.PHONE_USE,
                    )
                    yawns_flag = 1 if proc.state == DriverState.YAWNING else 0

                    _trigger_alarm_async(pred, alert_reasons, t, is_urgent, yawns_flag)

                    with state_lock:
                        current_state = {"pred": pred, "text": status_text}

                try:
                    proc.packet = packet
                    output_frame = draw_overlay(proc)
                except Exception as err:
                    print(f"[OVERLAY ERROR] {type(err).__name__}: {err}")
                    output_frame = frame
            else:
                output_frame = frame

            ok, buffer = cv2.imencode(
                '.jpg',
                output_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 65],
            )
            if not ok:
                continue

            try:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n'
                )
            except GeneratorExit:
                break

            elapsed = time.monotonic() - loop_start
            if elapsed < 0.065:
                time.sleep(0.065 - elapsed)
    finally:
        stop_worker.set()
        worker.join(timeout=1.5)
        try:
            with alarm_lock:
                alarm.reset()
        except Exception:
            pass
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        camera_lock.release()


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)