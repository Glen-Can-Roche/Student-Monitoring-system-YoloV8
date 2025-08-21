from ultralytics import YOLO
import cv2
import pandas as pd
from datetime import datetime, timedelta
import os

# --- Configuration ---
# 1. Load the model - CHOOSE THE BEST MODEL FOR YOUR i3 LAPTOP
# For an i3, start with the Nano model for speed. If the video is short or you care more about accuracy than processing time, you can try the Small model.
model = YOLO('yolov8n.pt')  # Best for speed on i3
# model = YOLO('yolov8s.pt') # Better accuracy, but slower

# 2. Define the path to your uploaded video file
input_video_path = "classroom1.mp4"  # <<< REPLACE THIS WITH YOUR VIDEO PATH

# 3. (Optional) Define a path to save the annotated output video
script_directory = os.path.dirname(os.path.abspath(__file__))
output_video_path = os.path.join(script_directory, "my_annotated_video.mp4")
enable_video_output = True  # Set to False if you only want the CSV log

# --- Initialize ---
# Open the video file
cap = cv2.VideoCapture(input_video_path)

# Get video properties to setup the output video writer
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Calculate time per frame for accurate timestamps
frame_duration = timedelta(seconds=1/fps)

# Setup the video writer if enabled
if enable_video_output:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# Initialize list to store data for EVERY frame
log_data = []
frame_count = 0
start_time = datetime.now()  # Base time for the video

# --- Process Video ---
print(f"Starting processing for: {os.path.basename(input_video_path)}")
print(f"Total frames to process: {total_frames}")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Finished processing video or reached end of file.")
        break

    frame_count += 1
    # Calculate a timestamp for this frame (simulates video time)
    current_time = start_time + (frame_duration * frame_count)
    timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    # Run YOLOv8 inference with tracking on the frame
    # 'persist=True' is crucial for tracking IDs across frames
    results = model.track(frame, persist=True, verbose=False, conf=0.5)  # conf is confidence threshold

    # Get the results for the first (and only) frame
    result = results[0]

    # Initialize counts for this frame
    frame_data = {
        'frame_number': frame_count,
        'timestamp': timestamp_str,
        'total_students': 0,
        'raised_hands': 0,
        'using_phone': 0,
        'person_writing': 0,
        # ... add other classes you are detecting
    }

    # Check if any objects were detected and tracked
    if result.boxes is not None and result.boxes.id is not None:
        # Get detected data
        boxes = result.boxes
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        # Count occurrences of each class in this frame
        for cls_id in class_ids:
            class_name = model.names[cls_id]
            # Map the detected class to our log categories
            if class_name == 'person':
                frame_data['total_students'] += 1
            elif class_name == 'cell phone':
                frame_data['using_phone'] += 1
            # Add more elif statements for your custom classes
            # elif class_name == 'raised_hand':
            #    frame_data['raised_hands'] += 1

    # Append this frame's data to the log
    log_data.append(frame_data)

    # (Optional) Generate and write the annotated frame to the output video
    if enable_video_output:
        annotated_frame = results[0].plot()  # This draws boxes and labels
        out.write(annotated_frame)

    # Print progress every 100 frames
    if frame_count % 100 == 0:
        print(f"Processed {frame_count}/{total_frames} frames...")

# --- Cleanup and Save ---
cap.release()
if enable_video_output:
    out.release()
    print(f"Annotated video saved to: {output_video_path}")

# Convert the log to a DataFrame and save
df = pd.DataFrame(log_data)
csv_filename = f"monitoring_log_{start_time.strftime('%Y%m%d_%H%M%S')}.csv"
df.to_csv(csv_filename, index=False)

print(f"\nProcessing complete! Data saved to '{csv_filename}'.")
print("\nSample of the logged data:")
print(df.head())  # Show the first few rows