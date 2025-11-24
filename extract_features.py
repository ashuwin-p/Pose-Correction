import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import multiprocessing

# --- CONFIGURATION ---
DATASET_ROOT = r"D:\PROJECT\Pose_Correction\dataset"
VIDEOS_DIR = os.path.join(DATASET_ROOT, "videos")
CSV_PATH = os.path.join(DATASET_ROOT, "Segmentation.csv")
OUTPUT_DIR = r"D:\PROJECT\Pose_Correction\processed_data"

# ST-GCN Input Config
MAX_FRAMES = 300 
# 0 = Lite (Fastest, Good for Realtime), 1 = Full (Balanced), 2 = Heavy
MODEL_COMPLEXITY = 0 
# Resize width to speed up MediaPipe inference (480px is standard for Pose)
PROCESS_WIDTH = 480 

def get_video_path(video_id, exercise_id, camera_id="Camera17"):
    """
    Constructs the path based on the directory tree.
    Camera17 usually has suffix '-30fps.mp4'
    Camera18 usually has suffix '-30fps-transposed.mp4'
    """
    ex_folder = f"Ex{exercise_id}"
    
    suffix = ""
    if camera_id == "Camera18":
        suffix = "-transposed"
        
    filename = f"{video_id}-{camera_id}-30fps{suffix}.mp4"
    return os.path.join(VIDEOS_DIR, ex_folder, filename)

def normalize_landmarks(landmarks):
    """
    Zero-centers the skeleton around the hip center.
    """
    # Extract x,y,z
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    
    # Hip Center = (Left Hip [23] + Right Hip [24]) / 2
    left_hip = coords[23]
    right_hip = coords[24]
    hip_center = (left_hip + right_hip) / 2
    
    # Subtract hip center from all points
    centered_coords = coords - hip_center
    return centered_coords

def process_single_row(row_data):
    """
    Worker function executed by each CPU core independently.
    """
    try:
        # Unpack data
        video_id = str(row_data['video_id']).strip()
        ex_id = row_data['exercise_id']
        start_frame = int(row_data['first_frame'])
        end_frame = int(row_data['last_frame'])
        label = int(row_data['correctness'])
        rep_num = row_data['repetition_number']

        # 1. Output Path Check (Resume Logic)
        label_str = "correct" if label == 1 else "incorrect"
        save_folder = os.path.join(OUTPUT_DIR, f"Ex{ex_id}", label_str)
        save_name = f"{video_id}_rep{rep_num}.npy"
        save_path = os.path.join(save_folder, save_name)

        if os.path.exists(save_path):
            return "skipped"

        # 2. Locate Video (Camera 17 is the primary frontal/side view)
        video_path = get_video_path(video_id, ex_id, "Camera17")
        if not os.path.exists(video_path):
            # Try Camera 18 if 17 is missing? Or just skip.
            return "missing_video"

        # 3. Initialize MediaPipe (MUST be done inside the process)
        mp_pose = mp.solutions.pose
        
        # Open Video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if start_frame >= total_frames:
            cap.release()
            return "frame_error"

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        sequence_data = []
        
        # Initialize Pose context manager
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=MODEL_COMPLEXITY,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:
            
            for f in range(start_frame, end_frame + 1):
                success, frame = cap.read()
                if not success:
                    break
                
                # OPTIMIZATION: Resize frame for speed
                h, w, _ = frame.shape
                scale = PROCESS_WIDTH / w
                new_h = int(h * scale)
                frame_resized = cv2.resize(frame, (PROCESS_WIDTH, new_h))
                
                # Convert to RGB
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                
                # Inference
                results = pose.process(frame_rgb)
                
                if results.pose_landmarks:
                    norm_data = normalize_landmarks(results.pose_landmarks.landmark)
                    sequence_data.append(norm_data)
                else:
                    # Missing detection: Append zeros (keeps temporal consistency)
                    sequence_data.append(np.zeros((33, 3)))

        cap.release()

        # 4. Post-Processing & Saving
        data_array = np.array(sequence_data)
        T_len, V, C = data_array.shape
        
        if T_len == 0:
            return "empty"

        # Pad or Truncate to MAX_FRAMES
        final_data = np.zeros((MAX_FRAMES, V, C))
        if T_len > MAX_FRAMES:
            final_data = data_array[:MAX_FRAMES]
        else:
            final_data[:T_len] = data_array
            
        # Transpose to ST-GCN format: (C, T, V, M)
        final_data = final_data.transpose(2, 0, 1) # (C, T, V)
        final_data = np.expand_dims(final_data, axis=-1) # (C, T, V, M)
        
        # Save to disk
        os.makedirs(save_folder, exist_ok=True)
        np.save(save_path, final_data)
        
        return "success"
    
    except Exception as e:
        return f"error: {e}"

def main():
    # 1. Load and Clean CSV
    print(f"Loading CSV from {CSV_PATH}...")
    try:
        # Try semicolon first as per REHAB dataset standard
        df = pd.read_csv(CSV_PATH, sep=';')
        if 'video_id' not in df.columns and len(df.columns) <= 1:
            df = pd.read_csv(CSV_PATH, sep=',') # Fallback
    except Exception as e:
        print(f"CSV Read Error: {e}")
        return

    # Clean column names (remove spaces)
    df.columns = df.columns.str.strip()
    
    if 'video_id' not in df.columns:
        print(f"CRITICAL ERROR: 'video_id' column not found. Found: {df.columns.tolist()}")
        return

    # Convert to list of dicts for parallel executor
    rows_list = df.to_dict('records')
    total_items = len(rows_list)
    
    # 2. Setup Multiprocessing
    num_cores = multiprocessing.cpu_count()
    print(f"\n--- CONFIGURATION ---")
    print(f"Items to process: {total_items}")
    print(f"System Cores:     {num_cores} (Will use all)")
    print(f"Model Complexity: {MODEL_COMPLEXITY} (Lite)")
    print(f"Process Width:    {PROCESS_WIDTH}px")
    print(f"Output Dir:       {OUTPUT_DIR}")
    print(f"---------------------\n")

    # 3. Run Parallel Extraction
    # Max_workers=None automatically uses all available processors (20 in your case)
    with ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_single_row, rows_list), total=total_items, unit="video"))

    print("\nExtraction Complete.")

if __name__ == '__main__':
    # Fix for some Windows multiprocessing environments
    multiprocessing.freeze_support()
    main()