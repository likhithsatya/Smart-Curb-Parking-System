# Smart Curb Parking: Parking Violation Detection

A computer vision prototype that flags curb-parking violations from uploaded images and video.

**Stack:** Python, YOLOv8 (Ultralytics), OpenCV, Streamlit, SQLite, pandas

## Features

- Detects cars, motorcycles, buses and trucks with YOLOv8
- Lets you draw the no-parking zone on a preview frame
- Tracks vehicles between frames and measures how long each one stays in the zone
- In video, flags a vehicle that overlaps the zone and stays past the time limit. In still images, flags on overlap alone
- Saves each violation to SQLite with its timestamp, frame, confidence, vehicle type and dwell time
- Exports violation history to CSV
- Shows a Gaussian blur and Canny edge preview

## How it works

```text
Image or video -> YOLOv8 vehicle detection -> centroid tracking -> zone overlap and dwell time -> SQLite record
```

Detection confidence, dwell time, zone overlap and video frame stride can all be adjusted in the sidebar. By default, a violation needs at least 15% overlap, for at least 10 seconds in video.

## Run it locally

The app is in the `New project` folder.

```bash
git clone https://github.com/likhithsatya/Smart-Curb-Parking-System.git
cd "Smart-Curb-Parking-System/New project"

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

Open the address Streamlit prints, usually http://localhost:8501. The YOLOv8 weights download on first use.

## Code guide

| File | Purpose |
| --- | --- |
| [`app.py`](New%20project/app.py) | Streamlit dashboard |
| [`src/detector.py`](New%20project/src/detector.py) | YOLOv8 vehicle detection |
| [`src/tracking.py`](New%20project/src/tracking.py) | Centroid tracking |
| [`src/violation.py`](New%20project/src/violation.py) | Zone overlap and dwell-time rules |
| [`src/storage.py`](New%20project/src/storage.py) | Violation history |

## Limitations and next steps

- Centroid tracking can lose vehicles in crowded scenes. ByteTrack or DeepSORT would be a stronger choice.
- The prototype doesn't read license plates.
- Zones are drawn per session, not saved per camera.
