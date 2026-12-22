#!/usr/bin/env python3
"""
Test script for the Person Finder System
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import Database
from face_recognition_module import FaceRecognition
from video_processor import VideoProcessor

def test_database():
    """Test database functionality"""
    print("Testing database...")
    db = Database()

    # Add a test person
    person_id = db.add_person("Test Person", "test_photo.jpg")
    print(f"Added person with ID: {person_id}")

    # Retrieve person
    person = db.get_person(person_id)
    print(f"Retrieved person: {person}")

    # Add detection
    db.add_detection(person_id, "Test Camera")
    print("Added detection")

    # Get last seen location
    location = db.get_last_seen_location(person_id)
    print(f"Last seen location: {location}")

def test_face_recognition():
    """Test face recognition functionality"""
    print("\nTesting face recognition...")
    fr = FaceRecognition()

    # Test face extraction (if test image exists)
    test_image = "test_image.jpg"
    if os.path.exists(test_image):
        faces = fr.extract_faces_from_image(test_image)
        print(f"Extracted {len(faces)} faces from test image")
    else:
        print("No test image found - skipping face extraction test")

def test_video_processor():
    """Test video processor"""
    print("\nTesting video processor...")
    vp = VideoProcessor()

    # Add a test camera (you would replace with actual RTSP URL)
    vp.add_camera_feed("test_video.mp4", "Test Location")
    print("Added test camera feed")

    # Note: Actual video processing would require video files or camera access
    print("Video processing test completed (no actual processing without video source)")

if __name__ == "__main__":
    print("Person Finder System - Test Script")
    print("=" * 40)

    test_database()
    test_face_recognition()
    test_video_processor()

    print("\nAll tests completed!")
    print("\nTo run the web application:")
    print("python app.py")
    print("\nThen open http://localhost:5000 in your browser")