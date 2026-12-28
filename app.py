from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from src.config import DB_PATH, DEFAULT_MODEL, FRAME_DIR, VIDEO_DIR, ensure_directories
from src.detector import VehicleDetector
from src.pipeline import IMAGE_TYPES, VIDEO_TYPES, process, read_first_frame
from src.storage import Store
from src.violation import Zone
from src.visualization import draw_zone

PREVIEW_WIDTH = 900


@st.cache_resource(show_spinner="Loading YOLOv8")
def load_detector(model_path: str) -> VehicleDetector:
    return VehicleDetector(model_path)


def main() -> None:
    st.set_page_config(page_title="Smart Curb Parking", layout="wide")
    ensure_directories()
    store = Store(DB_PATH)
    st.title("Smart Curb Parking")
    detect_tab, history_tab = st.tabs(["Check footage", "History"])
    with detect_tab:
        render_detect(store)
    with history_tab:
        render_history(store)


def render_detect(store: Store) -> None:
    with st.sidebar:
        st.header("Detection")
        model_path = st.text_input("YOLO model", DEFAULT_MODEL)
        confidence = st.slider("Minimum confidence", 0.10, 0.90, 0.35, 0.05)
        stride = st.slider("Check every Nth video frame", 1, 30, 5)

    upload = st.file_uploader("Image or video", type=[*IMAGE_TYPES, *VIDEO_TYPES])
    if upload is None:
        st.info("Upload street footage to begin.")
        return

    # The upload lives in a temporary folder that is removed when this run ends.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getbuffer())
        try:
            frame = read_first_frame(path)
        except ValueError as error:
            st.error(str(error))
            return
        zone = pick_zone(frame, store)
        if zone and st.button("Find violations", type="primary"):
            run(path, upload.name, zone, model_path, confidence, stride, store)
    show_result()


def pick_zone(frame, store: Store) -> Zone | None:
    zones = store.list_zones()
    st.subheader("No-parking zone")
    choice = st.selectbox("Zone", ["New zone", *zones])
    saved = zones.get(choice)
    points = st.session_state.setdefault("points", [])
    polygon = saved.polygon if saved else points
    height, width = frame.shape[:2]
    scale = min(1.0, PREVIEW_WIDTH / width)
    preview = cv2.cvtColor(draw_zone(frame, polygon), cv2.COLOR_BGR2RGB)
    preview = cv2.resize(preview, (round(width * scale), round(height * scale)))

    if saved:
        st.image(preview)
        st.caption(f"Limit {saved.dwell_seconds:g} s, overlap {saved.min_overlap:.0%}")
        if st.button("Delete this zone"):
            store.delete_zone(saved.name)
            st.rerun()
        return saved

    st.caption("Click each corner of the zone in order. Three or more corners make a zone.")
    click = streamlit_image_coordinates(preview, key="zone_click")
    if click and click != st.session_state.get("last_click"):
        st.session_state["last_click"] = click
        points.append((round(click["x"] / scale), round(click["y"] / scale)))
        st.rerun()
    if points and st.button("Start the zone again"):
        points.clear()
        st.rerun()

    left, middle, right = st.columns(3)
    name = left.text_input("Zone name", "Curb")
    dwell = middle.number_input("Allowed stop, seconds", 0.0, 3600.0, 10.0)
    overlap = right.slider("Share of vehicle inside zone", 0.01, 1.0, 0.15)
    if len(points) < 3:
        return None
    try:
        zone = Zone(name, list(points), dwell, overlap)
    except ValueError as error:
        st.error(str(error))
        return None
    if st.button("Save zone for this camera"):
        store.save_zone(zone)
        st.success(f"Saved {name}.")
    return zone


def run(path, source_name, zone, model_path, confidence, stride, store: Store) -> None:
    try:
        detector = load_detector(model_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        st.error(f"The model could not be loaded: {error}")
        return
    progress, live = st.progress(0.0, "Checking footage"), st.empty()

    def on_frame(fraction, annotated) -> None:
        progress.progress(fraction, "Checking footage")
        live.image(annotated, channels="BGR")

    try:
        result = process(
            path,
            detector,
            zone,
            store,
            FRAME_DIR,
            source_name,
            VIDEO_DIR / f"{uuid4().hex}.mp4",
            confidence,
            stride,
            on_frame,
        )
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        return
    finally:
        progress.empty()
        live.empty()
    st.session_state["result"] = result


def show_result() -> None:
    result = st.session_state.get("result")
    if result is None:
        return
    for column, label, value in zip(
        st.columns(3),
        ("Violations", "Vehicles seen", "Frames checked"),
        (len(result.events), result.vehicles_seen, result.frames_processed),
        strict=True,
    ):
        column.metric(label, value)
    if result.evidence is not None:
        st.image(result.evidence, channels="BGR", caption="Latest violation")
    else:
        st.image(result.last_frame, channels="BGR", caption="Last frame checked")
    if result.video_path and result.video_path.exists():
        st.download_button("Download annotated video", result.video_path.read_bytes(), "annotated.mp4", "video/mp4")
    else:
        image = cv2.imencode(".jpg", result.last_frame)[1].tobytes()
        st.download_button("Download annotated image", image, "annotated.jpg", "image/jpeg")


def render_history(store: Store) -> None:
    records = store.list_violations()
    if records.empty:
        st.info("No violations recorded yet.")
        return
    types = st.multiselect("Vehicle type", sorted(records.vehicle_type.unique()))
    sources = st.multiselect("Source", sorted(records.source_name.unique()))
    if types:
        records = records[records.vehicle_type.isin(types)]
    if sources:
        records = records[records.source_name.isin(sources)]
    if records.empty:
        st.info("No records match these filters.")
        return

    count, dwell, overlap = st.columns(3)
    count.metric("Violations", len(records))
    dwell.metric("Median stop when flagged", f"{records.dwell_time_seconds.median():.1f} s")
    overlap.metric("Median share in zone", f"{records.overlap_ratio.median():.0%}")
    left, right = st.columns(2)
    left.caption("By vehicle type")
    left.bar_chart(records.vehicle_type.value_counts())
    right.caption("By source")
    right.bar_chart(records.source_name.value_counts())

    st.dataframe(records.drop(columns="frame_image_path"), hide_index=True)
    st.download_button("Export CSV", records.to_csv(index=False), "parking_violations.csv", "text/csv")
    evidence = st.selectbox("Evidence image for record", records.id)
    image = Path(records.set_index("id").frame_image_path[evidence])
    if image.exists():
        st.image(str(image))
    else:
        st.warning("The evidence image for this record is missing.")
    if st.checkbox("I want to delete the whole history") and st.button("Delete history"):
        store.clear_violations()
        st.rerun()


if __name__ == "__main__":
    main()
