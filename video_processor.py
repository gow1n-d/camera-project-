import cv2
import threading
import time
import os
from face_recognition_module import FaceRecognition, FACE_RECOGNITION_AVAILABLE
from database import Database

# Import face_recognition only if available
if FACE_RECOGNITION_AVAILABLE:
    import face_recognition

class VideoProcessor:
    def __init__(self):
        self.face_recognition = FaceRecognition()
        self.database = Database()
        self.camera_feeds = []  # List of camera URLs or paths
        self.is_processing = False
        self.processing_threads = []

    def add_camera_feed(self, camera_url, location_name):
        """Add a camera feed to monitor"""
        self.camera_feeds.append({
            'url': camera_url,
            'location': location_name
        })

    def process_live_feeds(self):
        """Process all camera feeds to extract faces"""
        if self.is_processing:
            return

        self.is_processing = True
        self.processing_threads = []

        for camera in self.camera_feeds:
            thread = threading.Thread(target=self._process_single_feed, args=(camera,))
            thread.start()
            self.processing_threads.append(thread)

        # Wait for all threads to complete
        for thread in self.processing_threads:
            thread.join()

        self.is_processing = False

    def _process_single_feed(self, camera):
        """Process a single camera feed"""
        try:
            cap = cv2.VideoCapture(camera['url'])
            if not cap.isOpened():
                print(f"Could not open camera: {camera['location']}")
                return

            frame_count = 0
            while frame_count < 100:  # Process 100 frames per feed
                ret, frame = cap.read()
                if not ret:
                    break

                # Process every 30th frame to avoid too much processing
                if frame_count % 30 == 0:
                    self._process_frame(frame, camera['location'])

                frame_count += 1

            cap.release()

        except Exception as e:
            print(f"Error processing camera {camera['location']}: {e}")

    def _process_frame(self, frame, location):
        """Process a single frame to extract and identify faces"""
        if not FACE_RECOGNITION_AVAILABLE:
            # Use OpenCV face detection only
            faces = self.face_recognition.detect_faces_opencv(frame)
            if len(faces) > 0:
                print(f"Faces detected at {location} (face recognition not available)")
            return

        try:
            # Convert BGR to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Find faces in the frame
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known faces
                matches = face_recognition.compare_faces(
                    self.face_recognition.known_face_encodings,
                    face_encoding,
                    tolerance=0.6
                )

                if True in matches:
                    best_match_index = matches.index(True)
                    person_id = self.face_recognition.known_face_ids[best_match_index]

                    # Record detection
                    self.database.add_detection(person_id, location)
                    print(f"Person {person_id} detected at {location}")

        except Exception as e:
            print(f"Error processing frame: {e}")

    def check_live_cameras(self, person_id):
        """Check if person is currently visible in any live camera"""
        # This is a simplified version - in reality, you'd need to maintain
        # real-time tracking of current detections
        # For now, we'll check recent detections (last 5 minutes)
        recent_detections = self.database.get_recent_detections(person_id, limit=1)
        if recent_detections:
            location, timestamp = recent_detections[0]
            # Check if detection is within last 5 minutes
            from datetime import datetime, timedelta
            detection_time = datetime.fromisoformat(timestamp)
            if datetime.now() - detection_time < timedelta(minutes=5):
                return location
        return None

    def start_continuous_monitoring(self):
        """Start continuous monitoring of all camera feeds"""
        def monitor():
            while True:
                self.process_live_feeds()
                time.sleep(60)  # Check every minute

        monitoring_thread = threading.Thread(target=monitor)
        monitoring_thread.daemon = True
        monitoring_thread.start()