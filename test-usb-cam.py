import cv2
import time

## find cameras
def find_available_cameras(max_cameras=10):
    available_cameras = []
    
    # Loop through possible camera indices and test if the camera is available
    for camera_id in range(max_cameras):
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            available_cameras.append(camera_id)
            cap.release()  # Release the camera once it's confirmed to be working
    
    return available_cameras

available_cameras = find_available_cameras()

if available_cameras:
    print(f"Available camera IDs: {available_cameras}")
else:
    print("No cameras found.")

## set stream
id = input("input id to use for stream: ")
cap = cv2.VideoCapture(int(id))

## ArUco detection
arucoDict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
arucoParams = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(arucoDict, arucoParams)

time.sleep(2)
print("Starting stream, press 'q' to quit and 's' to save a frame")

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        print("failed to grab frame")
        break
    
    # frame = cv2.resize(frame, (1920, 1080))
    # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray=frame
    corners, ids, rejected = detector.detectMarkers(gray)
    print("Detected markers:", ids)
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(gray, corners, ids)
    
    cv2.imshow("frame", gray)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):           
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        cv2.imwrite(f"frame_{current_time}.png", frame)

cap.release()
cv2.destroyAllWindows()
