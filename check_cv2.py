
import cv2
try:
    print(f"OpenCV Version: {cv2.__version__}")
    detector = cv2.FaceDetectorYN
    recognizer = cv2.FaceRecognizerSF
    print("FaceDetectorYN and FaceRecognizerSF are available.")
except AttributeError:
    print("FaceDetectorYN or FaceRecognizerSF NOT available.")
