import os
import re
import io
import json
import cv2
import numpy as np
import pandas as pd
import mysql.connector
from flask import Flask, render_template, redirect, request, url_for, flash, session, Response

from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key='1122'

MODEL_PATH = "best-1.pt"
model = YOLO(MODEL_PATH)

CLASS_MAPPING = {
    0: "Hazard",
    1: "L",
    2: "No Entry",
    3: "R",
    4: "Round-About",
    5: "Speed Bump Ahead",
    6: "Speed Limit -100-",
    7: "Speed Limit -60-",
    8: "Speed Limit -70-",
    9: "Speed Limit -80-",
    10: "Speed Limit 30",
    11: "Stop",
    12: "do_not_turn_l",
    13: "do_not_turn_r",
    14: "green_traffic_light",
    15: "red_traffic_light",
    16: "yellow_traffic_light",
    17: "yield sign"
}

MODEL_PATH = "best-1.pt"
model = YOLO(MODEL_PATH)

# 1. Load your JSON data dynamically
JSON_PATH = os.path.join(os.path.dirname(__file__), 'traffic.json')

try:
    with open(JSON_PATH, 'r') as f:
        config_data = json.load(f)
    
    # 2. Build a lookup dictionary out of the JSON array on the fly
    # Keys will be 'class_name' (e.g., "Hazard") to easily look up details during model loops
    SIGN_RECOMMENDATIONS = {
        item['class_name']: {
            'display': item['display_name'],
            'rec': item['recommendation']
        }
        for item in config_data['classes']
    }
except Exception as e:
    print(f"Error loading traffic_signs.json: {e}")
    # Fallback structure just in case the file reading hits an issue
    SIGN_RECOMMENDATIONS = {}


def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="traffic_db"
    )

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/methodology')
def methodology():
    return render_template('courses.html')

@app.route('/login',methods=["GET","POST"])
def login():
    if request.method == "POST":
        email=request.form['email']
        password=request.form['password']

        if not re.match(r"[^@]+@[^@]+\.[^@]+",email):
            flash("Invalid email address","danger")
            return redirect(url_for('login'))
        
        if len(password) < 6:
            flash("Password must be atleast 6 characters","danger")
            return redirect(url_for('login'))
        
        conn=get_db_connection()
        cursor=conn.cursor(dictionary=True)

        cursor.execute("SELECT * FROM user WHERE email=%s",(email,))
        user=cursor.fetchone()

        cursor.close()
        conn.close()

        if user and check_password_hash(user['password'],password):
            session['user_id']=user['u_id']
            session['username']=user['uname']
            return redirect(url_for('index'))
        else:
            flash("Invalid email or password","danger")
            return redirect(url_for('login'))
        
    return render_template('login.html')


@app.route('/register',methods=['GET','POST'])
def register():
    if request.method =='POST':
        uname=request.form['uname']
        email=request.form['email']
        password=request.form['password']

        if not uname.strip():
            flash("Username is required","danger")
            return redirect(url_for('register'))
        
        if not re.match(r"[^@]+@[^@]+\.[^@]+",email):
            flash("Invalid email address","danger")
            return redirect(url_for('register'))
        
        if len(password) < 6:
            flash("Password must be atleast 6 characters","danger")
            return redirect(url_for('register'))
        
        hashed_password=generate_password_hash(password)
        conn=get_db_connection()
        cursor=conn.cursor()

        cursor.execute("SELECT u_id FROM user WHERE email=%s",(email,))
        if cursor.fetchone():
            flash("Email already registered","danger")
            cursor.close()
            conn.close()
            return redirect(url_for('register'))
        
        cursor.execute(
            "INSERT INTO user (uname,email,password) VALUES (%s,%s,%s)",
            (uname,email,hashed_password)
            )
        conn.commit()

        cursor.close()
        conn.close()

        flash("Registration successful.Please login","success")
        return redirect(url_for('login'))

    return render_template('register.html')


# ----------------------------------------------------
# Inference Engine Routes (Upload & Live Streaming)
# ----------------------------------------------------

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        flash("Please login to access the prediction page", "warning")
        return redirect(url_for('login'))

    mode = request.args.get('mode', 'upload')

    if request.method == 'POST':
        if 'test_image' not in request.files:
            flash('No file part found in request.', 'danger')
            return redirect(request.url)
            
        uploaded_file = request.files['test_image']
        
        if uploaded_file.filename == '':
            flash('No file selected for classification.', 'warning')
            return redirect(request.url)

        try:
            upload_dir = os.path.join(app.root_path, 'static', 'uploads')
            os.makedirs(upload_dir, exist_ok=True)
            
            filename = secure_filename(uploaded_file.filename)
            file_path = os.path.join(upload_dir, filename)
            uploaded_file.save(file_path)

            results = model(file_path)
            annotated_frame = results[0].plot()
            cv2.imwrite(file_path, annotated_frame)
            
            detected_classes = []
            detected_items = []
            
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    confidence = round(float(box.conf[0].item()) * 100, 1)
                    class_name = CLASS_MAPPING.get(class_id, "Unknown")
                    
                    # DEBUG PRINT: Look at your terminal when you upload an image!
                    print(f"DEBUG: Model found Class ID {class_id} -> Name: '{class_name}'")
                    
                    # Strict matching with fallback protection
                    if class_name in SIGN_RECOMMENDATIONS:
                        info_data = SIGN_RECOMMENDATIONS[class_name]
                    else:
                        print(f"WARNING: '{class_name}' was NOT found in your traffic.json keys!")
                        info_data = {
                            "display": class_name, 
                            "rec": "Proceed with alertness. Recommendation missing from JSON configuration."
                        }
                    
                    if info_data["display"] not in detected_classes:
                        detected_classes.append(info_data["display"])
                    
                    detected_items.append({
                        'label': info_data["display"],
                        'confidence': confidence,
                        'recommendation': info_data["rec"]
                    })

            if detected_classes:
                prediction_text = f"Detected Traffic Signs: {', '.join(detected_classes)}"
            else:
                prediction_text = "No recognizable traffic signs detected."

            user_image_url = f"uploads/{filename}"

            return render_template(
                'predict.html', 
                prediction_text=prediction_text, 
                user_image=user_image_url,
                detected_items=detected_items,
                prediction_executed=True,
                mode=mode
            )

        except Exception as e:
            flash(f"An error occurred during inference: {str(e)}", "danger")
            return redirect(request.url)

    return render_template('predict.html', prediction_text=None, user_image=None, detected_items=None, prediction_executed=False, mode=mode)


def generate_frames():
    """Webcam Frame Generator Engine with Live Instructions Box Overlay."""
    camera = cv2.VideoCapture(0)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            results = model(frame)
            annotated_frame = results[0].plot()
            
            # Extract live labels for instruction banner overlays
            if len(results[0].boxes) > 0:
                best_box = max(results[0].boxes, key=lambda b: float(b.conf[0].item()))
                best_id = int(best_box.cls[0].item())
                best_name = CLASS_MAPPING.get(best_id, "Unknown")
                
                meta_info = SIGN_RECOMMENDATIONS.get(best_name, {"display": "Unknown", "rec": "Drive safely."})
                instruction_str = f"ACTION: {meta_info['rec']}"
                
                # Render semi-transparent background overlay text bar on frame
                h, w, _ = annotated_frame.shape
                cv2.rectangle(annotated_frame, (0, h - 45), (w, h), (0, 0, 0), -1)
                cv2.putText(annotated_frame, instruction_str, (15, h - 15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    camera.release()

@app.route('/video_feed')
def video_feed():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True, port=4000, threaded=True, use_reloader=False)