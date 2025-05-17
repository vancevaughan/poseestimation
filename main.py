import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Function to calculate angle between three points
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return angle if angle <= 180.0 else 360 - angle

# Process video
def analyze_video(input_path, output_path="output.mp4"):
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                # Example: Get landmarks for shoulder, elbow, wrist
                landmarks = results.pose_landmarks.landmark
                shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * width,
                            landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * height]
                elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * width,
                         landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * height]
                wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * width,
                         landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * height]
                
                angle = calculate_angle(shoulder, elbow, wrist)
                cv2.putText(image, f'Elbow Angle: {int(angle)} deg',
                            (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            out.write(image)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Annotated video saved to {output_path}")

# run
if __name__ == "__main__":
    analyze_video('input.mov')