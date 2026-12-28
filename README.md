# Smart Curb Parking

Finds vehicles that stop too long in a no-parking zone, from an image or a video, and keeps the evidence.

**Stack:** Python, YOLOv8 (Ultralytics), ByteTrack, OpenCV, Streamlit, SQLite

![A car flagged inside a no-parking zone](docs/violation.png)

## The problem

Seeing that a car stopped is easy. The useful question is whether it stopped in the wrong place, for longer than allowed. This project answers that with a detector, a tracker and one rule anyone can check.

## What it does

- Detects cars, motorcycles, buses and trucks in images and videos
- Lets you click the corners of a no-parking zone, and save zones for each camera with their own limits
- Follows each vehicle between frames and times how long it stays in the zone
- Flags a vehicle once, with an evidence image, vehicle type, confidence, time stopped and share inside the zone
- Produces an annotated video or image to download
- Shows a filterable history with charts and CSV export
- Runs from the command line too

## How it works

```mermaid
flowchart LR
    A[Image or video] --> B[YOLOv8<br/>detector.py]
    B --> C[ByteTrack<br/>tracking.py]
    C --> D[Zone and time rule<br/>violation.py]
    D --> E[(SQLite<br/>storage.py)]
    D --> F[Annotated output<br/>visualization.py]
    E --> G[Streamlit history<br/>app.py]
```

`pipeline.py` joins the steps. The app, the command line and the tests all use it.

**The rule.** A vehicle's clock starts when enough of its box is inside the zone (15% by default). It is flagged when the clock reaches the limit (10 seconds by default). Only being *seen outside* the zone for over a second resets the clock. Being hidden by passing traffic does not.

A single image has no clock, so overlap alone decides.

## Run it

Python 3.12 is what the tests use.

```bash
git clone https://github.com/likhithsatya/Smart-Curb-Parking-System.git
cd Smart-Curb-Parking-System
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The YOLOv8 weights (6 MB) download on first use.

Command line:

```bash
python cli.py street.mp4 --zone "10,45 345,45 345,300 10,300" --dwell 5 --video-out out.mp4
```

Docker:

```bash
docker build -t smart-curb . && docker run -p 8501:8501 smart-curb
```

Settings are listed in [.env.example](.env.example).

## Measured results

### Tracking and rule

`python -m eval.simulate` runs 100 simulated streets where the right answer is known. Cars park, stop briefly or drive past, and passing traffic hides the parked ones. It compares this version with the project's first tracker, which matched vehicles by nearest center point.

| Boxes the detector misses | Tracker | Precision | Recall | Identity switches |
| --- | --- | --- | --- | --- |
| 0% | First version | 0.966 | 0.960 | 1249 |
| 0% | **ByteTrack** | **1.000** | **1.000** | **373** |
| 10% | First version | 0.954 | 0.907 | 1429 |
| 10% | **ByteTrack** | **1.000** | **1.000** | **348** |
| 30% | First version | 0.956 | 0.849 | 1961 |
| 30% | **ByteTrack** | **1.000** | **1.000** | **476** |

This is a simulation. It tests the tracking and timing logic, not performance on real streets.

### Detection

`python -m eval.detector` measures the stock YOLOv8n weights on coco128, for vehicle classes only.

| Input | mAP50 | mAP50-95 |
| --- | --- | --- |
| Plain frames | **0.592** | **0.469** |
| With the first version's edge overlay | 0.561 | 0.430 |

The edge overlay lowered accuracy, so it was removed. coco128 has only 70 vehicles and comes from the data the weights were trained on, so use these numbers to compare settings, not as an accuracy claim. Pass `--data your_data.yaml` to measure your own footage.

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # one test downloads the YOLOv8 weights; skip it with -m "not model"
ruff check .
```

## Limits

- The stock model misses many vehicles seen from directly above. In a top-down test clip it lost clearly visible cars. A street-level or angled camera works better, and that view would need fine-tuning.
- Accuracy has not been measured on labelled curb footage.
- It works on uploaded files, not live cameras.
- It doesn't read license plates or decide whether a stop was legal. A person should review every flag.
- Overlap uses the vehicle's box, not its footprint on the road, so a tall vehicle beside a zone can overlap it.

## Next

- Label a small set of real curb footage and fine-tune on it
- Map the image to road coordinates, so overlap uses the vehicle's footprint

## Credits

Demo footage: [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos). Ultralytics YOLOv8 is licensed under AGPL-3.0, which matters if you reuse this commercially.
