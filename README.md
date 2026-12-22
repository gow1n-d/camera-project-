# Person Finder System

A computer vision system that extracts people from CCTV video feeds, stores their images, and allows searching for individuals by uploading photos.

## Features

- **Face Detection**: Extracts faces from live CCTV video feeds using OpenCV
- **Face Recognition**: Matches uploaded photos against known individuals (requires face_recognition library)
- **Location Tracking**: Tracks where and when people were last seen
- **Live Monitoring**: Real-time checking of camera feeds for person detection
- **Web Interface**: Simple web app for uploading and searching photos
- **Fallback Support**: Works with basic face detection even without advanced recognition

## Installation

1. **Clone or download the project files**

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

3. **Optional: Install face recognition (recommended for better accuracy):**
```bash
# On Windows, you may need to install CMake first:
pip install cmake

# Then install face-recognition:
pip install face-recognition
```

**Note:** If face-recognition installation fails, the system will still work with OpenCV's basic face detection, but face matching will be limited.

## Usage

### Running the Application

```bash
python app.py
```

Then open your browser and go to `http://localhost:5000`

### Adding People to Database

Use the `/add_person` endpoint or modify the code to add known individuals:

```python
from database import Database
db = Database()
person_id = db.add_person("John Doe", "path/to/john_photo.jpg")
```

### Setting Up Camera Feeds

In your code, add camera feeds:

```python
from video_processor import VideoProcessor

processor = VideoProcessor()
processor.add_camera_feed('rtsp://camera1_ip/stream', 'Entrance')
processor.add_camera_feed('rtsp://camera2_ip/stream', 'Parking Lot')
```

### Finding People

1. Upload a photo through the web interface
2. The system will:
   - Check if the person exists in the database
   - Search live camera feeds for the person
   - Return live location if found, or last seen location if not currently visible

## API Endpoints

- `GET /` - Web interface
- `POST /upload` - Upload photo to search for person
- `POST /extract_faces` - Trigger face extraction from video feeds
- `POST /add_person` - Add new person to database

## Configuration

- Database: SQLite (`people.db`)
- Upload folder: `uploads/`
- Extracted faces: `extracted_faces/`
- Web server: Flask on port 5000

## Testing

Run the test script to verify functionality:

```bash
python test.py
```

## Requirements

- Python 3.7+
- OpenCV
- Flask
- NumPy (< 2.0 for OpenCV compatibility)
- Pillow
- face-recognition (optional, for advanced face matching)

## System Architecture

1. **Database Layer**: SQLite database for storing people and detection records
2. **Face Recognition Module**: Handles face detection and matching with fallback to OpenCV
3. **Video Processor**: Processes live video feeds and extracts faces
4. **Web Application**: Flask-based interface for user interaction

## Limitations

- Face recognition accuracy depends on lighting and image quality
- Real-time processing may require GPU acceleration for multiple cameras
- Current implementation uses basic face detection when face_recognition is unavailable
- Location tracking is simplified and may need enhancement for production use

## Future Enhancements

- Real-time streaming video processing
- Multiple face recognition algorithms
- Advanced location tracking with maps
- Mobile app interface
- Integration with existing CCTV systems