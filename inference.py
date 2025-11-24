import cv2
import numpy as np
import torch
import mediapipe as mp
import pyttsx3
import threading
import time
from collections import deque
from model import STGCN_Model

# --- CONFIGURATION ---
MODEL_PATH = "best_stgcn.pth"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_FRAMES = 300       # Fixed input size for ST-GCN [cite: 52]
CONFIDENCE_THRESHOLD = 0.70 
# We maintain the exact resolution used in training for the AI input
AI_INPUT_DIM = (480, 360) 

# --- 1. ENHANCED AUDIO SYSTEM ---
# Uses a lock to prevent the speech engine from overlapping/crashing
audio_lock = threading.Lock()

def speak(text):
    """
    Async speech generation.
    Paper mentions 'Audio cues generated using text-to-speech'[cite: 240].
    """
    def _run():
        if audio_lock.acquire(blocking=False): 
            try:
                # Re-initialize engine per thread for stability
                engine = pyttsx3.init()
                engine.setProperty('rate', 150) # Speed up slightly
                engine.say(text)
                engine.runAndWait()
            except:
                pass
            finally:
                audio_lock.release()
    thread = threading.Thread(target=_run)
    thread.start()

# --- 2. SETUP MEDIAPIPE ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False, 
    model_complexity=0,  # 'Lite' model [cite: 7]
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

def normalize_landmarks(landmarks):
    """Zero-center the body around the hip center[cite: 53]."""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    left_hip = coords[23]
    right_hip = coords[24]
    hip_center = (left_hip + right_hip) / 2
    return coords - hip_center

def draw_ui(frame, status, confidence, prob_incorrect, prob_correct):
    """
    Draws a modern UI overlay.
    Paper mentions 'Visual overlays... helping in sustaining proper alignment'[cite: 9].
    """
    h, w, _ = frame.shape
    
    # --- 1. Top Status Banner ---
    # Color Selection
    if status == "Correct":
        color = (0, 200, 0) # Green
        icon = "OK"
    elif status == "Incorrect":
        color = (0, 0, 200) # Red
        icon = "BAD"
    else:
        color = (50, 50, 50) # Gray
        icon = "..."

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Text info
    cv2.putText(frame, f"STATUS: {status}", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
    cv2.putText(frame, f"CONF: {confidence:.1f}%", (w - 250, 50), cv2.FONT_HERSHEY_DUPLEX, 0.8, (200, 200, 200), 1)

    # --- 2. Side Panel (Probabilities) ---
    # Draw bars to visualize what the AI is thinking (Raw Probabilities)
    panel_w = 200
    panel_h = 120
    panel_x = 20
    panel_y = 100
    
    # Background
    sub_overlay = frame.copy()
    cv2.rectangle(sub_overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0,0,0), -1)
    cv2.addWeighted(sub_overlay, 0.5, frame, 0.5, 0, frame)
    
    # Bar Chart Settings
    bar_max_w = 120
    
    # Correct Bar (Green)
    cv2.putText(frame, "Good:", (panel_x + 10, panel_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    bar_w_good = int(bar_max_w * prob_correct)
    cv2.rectangle(frame, (panel_x + 60, panel_y + 25), (panel_x + 60 + bar_w_good, panel_y + 45), (0, 200, 0), -1)
    
    # Incorrect Bar (Red)
    cv2.putText(frame, "Bad:", (panel_x + 10, panel_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    bar_w_bad = int(bar_max_w * prob_incorrect)
    cv2.rectangle(frame, (panel_x + 60, panel_y + 65), (panel_x + 60 + bar_w_bad, panel_y + 85), (0, 0, 200), -1)

def run_inference():
    # --- Load Model ---
    print(f"Loading Model from {MODEL_PATH}...")
    model = STGCN_Model(num_classes=2, in_channels=3).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
    except FileNotFoundError:
        print("ERROR: Model not found!")
        return
    print("System Ready. Press 'ESC' to exit.")

    cap = cv2.VideoCapture(0)
    
    # Data Buffer
    frame_buffer = deque(maxlen=MAX_FRAMES)
    labels = {0: "Incorrect", 1: "Correct"}
    
    # Logic Variables
    current_status = "Waiting..."
    prev_status = "Waiting..."
    current_conf = 0.0
    prob_incorrect = 0.0
    prob_correct = 0.0
    
    # Audio Timing
    last_spoken_time = 0
    reminder_cooldown = 4.0 # Seconds between reminders

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 1. Mirror Flip (User Experience)
        frame = cv2.flip(frame, 1)

        # 2. AI Preprocessing
        # We create a small copy specifically for the AI
        # This keeps the model happy (480x360) while preserving the high-res display
        ai_frame = cv2.resize(frame, AI_INPUT_DIM)
        ai_frame_rgb = cv2.cvtColor(ai_frame, cv2.COLOR_BGR2RGB)
        
        # 3. Pose Estimation
        results = pose.process(ai_frame_rgb)

        if results.pose_landmarks:
            # Draw Skeleton on the MAIN frame (High Res)
            # MediaPipe landmarks are normalized (0-1), so they scale automatically!
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            # Normalize Data for Model
            norm_data = normalize_landmarks(results.pose_landmarks.landmark)
            frame_buffer.append(norm_data)
            
            # 4. ST-GCN Inference
            if len(frame_buffer) > 30:
                data_np = np.array(frame_buffer)
                
                # Padding Logic
                T_curr = data_np.shape[0]
                if T_curr < MAX_FRAMES:
                    pad = np.zeros((MAX_FRAMES - T_curr, 33, 3))
                    data_np = np.vstack((data_np, pad))
                
                # Tensor Creation
                tensor = torch.tensor(data_np, dtype=torch.float32)
                tensor = tensor.permute(2, 0, 1).unsqueeze(0).unsqueeze(-1).to(DEVICE)
                
                with torch.no_grad():
                    output = model(tensor)
                    probs = torch.softmax(output, dim=1)
                    conf, pred_idx = torch.max(probs, 1)
                    
                    # Store Raw Probs for UI
                    prob_incorrect = probs[0][0].item()
                    prob_correct = probs[0][1].item()
                    
                    if conf.item() > CONFIDENCE_THRESHOLD:
                        new_status = labels[pred_idx.item()]
                        current_conf = conf.item() * 100
                        
                        # --- SMART AUDIO LOGIC ---
                        now = time.time()
                        
                        # Trigger A: Status Changed (Correct <-> Incorrect)
                        if new_status != prev_status:
                            speak(new_status) # Speak immediately
                            prev_status = new_status
                            last_spoken_time = now
                        
                        # Trigger B: Nagging (Stuck on Incorrect)
                        elif new_status == "Incorrect" and (now - last_spoken_time > reminder_cooldown):
                            speak("Incorrect posture")
                            last_spoken_time = now
                        
                        current_status = new_status

        # 5. Draw UI
        draw_ui(frame, current_status, current_conf, prob_incorrect, prob_correct)
        
        cv2.imshow('ST-GCN Pose Correction', frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()