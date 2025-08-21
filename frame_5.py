from ultralytics import YOLO
import cv2
import pandas as pd
from datetime import datetime, timedelta
import os

# --- Configuration ---
model = YOLO('yolov8n.pt')
input_video_path = "classroom1.mp4"

# 1. DEFINE YOUR FRAME SKIP INTERVAL HERE
frame_skip_interval = 5  # Process every 5th frame. Change to 10 for every 10th frame.

script_directory = os.path.dirname(os.path.abspath(__file__))
output_video_path = os.path.join(script_directory, "my_annotated_video1.mp4")
enable_video_output = True

# --- Initialize ---
cap = cv2.VideoCapture(input_video_path)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_duration = timedelta(seconds=1/fps)

if enable_video_output:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

log_data = []
frame_count = 0
start_time = datetime.now()

# 2. Initialize variables to hold the last known results
last_results = None
print(f"Starting processing. Will analyze every {frame_skip_interval} frames.")

# --- Process Video ---
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1
    current_time = start_time + (frame_duration * frame_count)
    timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    # 3. THE CORE LOGIC: Check if this is a frame we should process
    process_this_frame = (frame_count % frame_skip_interval == 1) or (frame_count == 1)
    # How it works:
    # % is the modulo operator. It gives the remainder of a division.
    # frame_count % 5 == 1 is true for frames 1, 6, 11, 16, etc.

    annotated_frame = frame.copy() # Create a base frame for annotation

    if process_this_frame:
        # Run YOLOv8 inference on this target frame
        results = model.track(frame, persist=True, verbose=False, conf=0.5)
        last_results = results  # Store the results to use for skipped frames
        # print(f"Processing frame {frame_count}") # Uncomment to see when it processes
    else:
        # For skipped frames, use the results from the last processed frame
        results = last_results

    # 4. Only try to log data if we have valid results (at least from one previous run)
    frame_data = {
        'frame_number': frame_count,
        'timestamp': timestamp_str,
        'processed_frame': process_this_frame, # Useful for debugging your log
        'total_students': 0,
        'using_phone': 0,
    }

    if results is not None:
        result = results[0]
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes
            class_ids = boxes.cls.cpu().numpy().astype(int)
            # track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

            for cls_id in class_ids:
                class_name = model.names[cls_id]
                if class_name == 'person':
                    frame_data['total_students'] += 1
                elif class_name == 'cell phone':
                    frame_data['using_phone'] += 1

        # Generate the annotated visualization for EVERY frame
        # This draws the boxes from the last results onto the current frame
        annotated_frame = results[0].plot()

    # Append data and write the frame (we do this for every frame)
    log_data.append(frame_data)
    if enable_video_output:
        out.write(annotated_frame)

    # Print progress
    if frame_count % 100 == 0:
        print(f"Processed {frame_count}/{total_frames} frames...")

# --- Cleanup and Save ---
cap.release()
if enable_video_output:
    out.release()
    print(f"Annotated video saved to: {output_video_path}")

df = pd.DataFrame(log_data)
csv_filename = f"monitoring_log_skip{frame_skip_interval}_{start_time.strftime('%Y%m%d_%H%M%S')}.csv"
df.to_csv(csv_filename, index=False)

print(f"\nProcessing complete! Data saved to '{csv_filename}'.")
print(f"Analysis was performed on {df['processed_frame'].sum()} out of {frame_count} total frames.")
print("\nSample of the logged data:")
print(df.head(10)) # Show the first 10 rows to see the pattern