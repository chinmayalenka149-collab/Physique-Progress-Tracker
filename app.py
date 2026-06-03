from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import mediapipe as mp
except Exception:
    mp = None


DATA_DIR = Path("data")
MEASUREMENTS_FILE = DATA_DIR / "measurements.csv"
PHOTO_DIR = DATA_DIR / "photos"
POSE_UNAVAILABLE_MESSAGE = (
    "Photo upload still works. Install a MediaPipe build with the legacy solutions API "
    "to enable pose metrics."
)

MEASUREMENT_COLUMNS = [
    "date",
    "weight_kg",
    "body_fat_percent",
    "chest_cm",
    "waist_cm",
    "hips_cm",
    "arm_cm",
    "thigh_cm",
    "notes",
]


def ensure_storage() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    PHOTO_DIR.mkdir(exist_ok=True)
    if not MEASUREMENTS_FILE.exists():
        pd.DataFrame(columns=MEASUREMENT_COLUMNS).to_csv(MEASUREMENTS_FILE, index=False)


@st.cache_data(show_spinner=False)
def load_measurements() -> pd.DataFrame:
    ensure_storage()
    frame = pd.read_csv(MEASUREMENTS_FILE)
    if frame.empty:
        return pd.DataFrame(columns=MEASUREMENT_COLUMNS)

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    number_columns = [column for column in MEASUREMENT_COLUMNS if column not in {"date", "notes"}]
    for column in number_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["date"]).sort_values("date")


def save_measurements(frame: pd.DataFrame) -> None:
    ensure_storage()
    output = frame.copy()
    if not output.empty:
        output["date"] = pd.to_datetime(output["date"]).dt.strftime("%Y-%m-%d")
    output.to_csv(MEASUREMENTS_FILE, index=False)
    load_measurements.clear()


def append_measurement(row: dict) -> None:
    frame = load_measurements()
    updated = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    save_measurements(updated)


def get_delta(frame: pd.DataFrame, column: str) -> float | None:
    values = frame[column].dropna()
    if len(values) < 2:
        return None
    return float(values.iloc[-1] - values.iloc[-2])


def format_delta(value: float | None, suffix: str = "") -> str | None:
    if value is None:
        return None
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.1f}{suffix}"


def analyze_pose(image: Image.Image) -> tuple[Image.Image, dict[str, float | str]]:
    if mp is None:
        return image, {"status": "MediaPipe is not available in this environment."}
    if not hasattr(mp, "solutions"):
        return image, {
            "status": "Pose analysis is unavailable with this MediaPipe build.",
            "detail": POSE_UNAVAILABLE_MESSAGE,
        }

    rgb = np.array(image.convert("RGB"))
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        result = pose.process(rgb)

    if not result.pose_landmarks:
        return image, {"status": "No full-body pose was detected."}

    annotated = rgb.copy()
    mp.solutions.drawing_utils.draw_landmarks(
        annotated,
        result.pose_landmarks,
        mp.solutions.pose.POSE_CONNECTIONS,
    )

    height, width = rgb.shape[:2]
    landmarks = result.pose_landmarks.landmark
    pose_landmark = mp.solutions.pose.PoseLandmark

    def point(name: str) -> np.ndarray:
        landmark = landmarks[getattr(pose_landmark, name).value]
        return np.array([landmark.x * width, landmark.y * height], dtype=float)

    left_shoulder = point("LEFT_SHOULDER")
    right_shoulder = point("RIGHT_SHOULDER")
    left_hip = point("LEFT_HIP")
    right_hip = point("RIGHT_HIP")

    shoulder_width = float(np.linalg.norm(left_shoulder - right_shoulder))
    hip_width = float(np.linalg.norm(left_hip - right_hip))
    ratio = shoulder_width / hip_width if hip_width else 0

    return Image.fromarray(annotated), {
        "status": "Pose detected",
        "shoulder_width_px": shoulder_width,
        "hip_width_px": hip_width,
        "shoulder_to_hip_ratio": ratio,
    }


def render_empty_state() -> None:
    st.info("Add your first measurement to start building your dashboard.")


def render_overview(frame: pd.DataFrame, height_cm: float, target_weight: float) -> None:
    latest = frame.iloc[-1] if not frame.empty else None

    metric_columns = st.columns(4)
    if latest is None:
        for column, label in zip(metric_columns, ["Weight", "Body Fat", "Waist", "Target"]):
            column.metric(label, "No data")
        render_empty_state()
        return

    weight = latest["weight_kg"]
    body_fat = latest["body_fat_percent"]
    waist = latest["waist_cm"]
    bmi = weight / ((height_cm / 100) ** 2) if height_cm and not pd.isna(weight) else None

    metric_columns[0].metric("Weight", f"{weight:.1f} kg", format_delta(get_delta(frame, "weight_kg"), " kg"))
    metric_columns[1].metric(
        "Body Fat",
        "No data" if pd.isna(body_fat) else f"{body_fat:.1f}%",
        format_delta(get_delta(frame, "body_fat_percent"), "%"),
    )
    metric_columns[2].metric("Waist", "No data" if pd.isna(waist) else f"{waist:.1f} cm")
    metric_columns[3].metric("BMI", "No data" if bmi is None else f"{bmi:.1f}")

    progress_columns = st.columns(2)
    with progress_columns[0]:
        st.subheader("Weight Trend")
        chart = frame[["date", "weight_kg"]].dropna()
        if chart.empty:
            st.write("No weight entries yet.")
        else:
            st.line_chart(chart.set_index("date"))

    with progress_columns[1]:
        st.subheader("Body Measurements")
        measurement_chart = frame[["date", "chest_cm", "waist_cm", "hips_cm", "arm_cm", "thigh_cm"]].dropna(
            how="all",
            subset=["chest_cm", "waist_cm", "hips_cm", "arm_cm", "thigh_cm"],
        )
        if measurement_chart.empty:
            st.write("No measurement entries yet.")
        else:
            st.line_chart(measurement_chart.set_index("date"))

    if target_weight and not pd.isna(weight):
        remaining = weight - target_weight
        st.caption(f"Target weight: {target_weight:.1f} kg. Difference from current weight: {remaining:.1f} kg.")


def render_measurement_form() -> None:
    with st.form("measurement_form", clear_on_submit=True):
        form_columns = st.columns(3)
        entry_date = form_columns[0].date_input("Date", value=date.today())
        weight_kg = form_columns[1].number_input("Weight kg", min_value=0.0, value=75.0, step=0.1)
        body_fat = form_columns[2].number_input("Body fat percent", min_value=0.0, max_value=80.0, value=15.0, step=0.1)

        body_columns = st.columns(5)
        chest = body_columns[0].number_input("Chest cm", min_value=0.0, value=0.0, step=0.1)
        waist = body_columns[1].number_input("Waist cm", min_value=0.0, value=0.0, step=0.1)
        hips = body_columns[2].number_input("Hips cm", min_value=0.0, value=0.0, step=0.1)
        arm = body_columns[3].number_input("Arm cm", min_value=0.0, value=0.0, step=0.1)
        thigh = body_columns[4].number_input("Thigh cm", min_value=0.0, value=0.0, step=0.1)

        notes = st.text_area("Notes", height=80)
        submitted = st.form_submit_button("Save Measurement", use_container_width=True)

    if submitted:
        append_measurement(
            {
                "date": entry_date.isoformat(),
                "weight_kg": weight_kg,
                "body_fat_percent": body_fat,
                "chest_cm": np.nan if chest == 0 else chest,
                "waist_cm": np.nan if waist == 0 else waist,
                "hips_cm": np.nan if hips == 0 else hips,
                "arm_cm": np.nan if arm == 0 else arm,
                "thigh_cm": np.nan if thigh == 0 else thigh,
                "notes": notes,
            }
        )
        st.success("Measurement saved.")
        st.rerun()


def render_photo_tools() -> None:
    if mp is None:
        st.info("Photo upload still works. MediaPipe is not available in this environment.")
    elif not hasattr(mp, "solutions"):
        st.info(POSE_UNAVAILABLE_MESSAGE)

    uploaded = st.file_uploader("Progress photo", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return

    image = Image.open(uploaded)
    left, right = st.columns(2)
    left.image(image, caption="Original", use_container_width=True)

    annotated, metrics = analyze_pose(image)
    right.image(annotated, caption="Pose analysis", use_container_width=True)

    st.subheader("Photo Metrics")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Status", str(metrics.get("status", "Ready")))
    if "detail" in metrics:
        st.caption(str(metrics["detail"]))
    if "shoulder_width_px" in metrics:
        metric_columns[1].metric("Shoulder Width", f"{metrics['shoulder_width_px']:.0f} px")
        metric_columns[2].metric("Shoulder/Hip Ratio", f"{metrics['shoulder_to_hip_ratio']:.2f}")

    if st.button("Save Photo", use_container_width=True):
        safe_name = f"{date.today().isoformat()}_{uploaded.name}".replace(" ", "_")
        save_path = PHOTO_DIR / safe_name
        ensure_storage()
        image.save(save_path)
        st.success(f"Saved to {save_path}")


def render_data_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        render_empty_state()
        return

    edited = st.data_editor(
        frame,
        use_container_width=True,
        num_rows="dynamic",
        column_config={"date": st.column_config.DateColumn("Date")},
    )

    action_columns = st.columns([1, 1, 4])
    if action_columns[0].button("Save Table"):
        save_measurements(edited)
        st.success("Table saved.")
        st.rerun()

    csv = edited.to_csv(index=False).encode("utf-8")
    action_columns[1].download_button("Download CSV", csv, "physique_measurements.csv", "text/csv")


def main() -> None:
    st.set_page_config(page_title="Physique Progress Tracker", layout="wide")
    ensure_storage()

    st.title("Physique Progress Tracker")

    with st.sidebar:
        st.header("Profile")
        height_cm = st.number_input("Height cm", min_value=1.0, value=175.0, step=0.5)
        target_weight = st.number_input("Target weight kg", min_value=1.0, value=75.0, step=0.5)

    frame = load_measurements()
    overview_tab, log_tab, photo_tab, data_tab = st.tabs(["Overview", "Measurements", "Photos", "Data"])

    with overview_tab:
        render_overview(frame, height_cm, target_weight)

    with log_tab:
        render_measurement_form()

    with photo_tab:
        render_photo_tools()

    with data_tab:
        render_data_table(frame)


if __name__ == "__main__":
    main()
