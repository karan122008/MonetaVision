import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="MonetaVision", page_icon="🪙", layout="wide")

st.title("🪙 MonetaVision")
st.subheader("Smart Indian Coin Detection, Counting & Analytics")
st.caption("A lightweight computer-vision prototype using Python, OpenCV and NumPy.")

DENOMINATIONS = [1, 2, 5, 10]

def detect_coins(rgb, dp, min_dist, param1, param2, min_radius, max_radius):
    """Detect coin-like circles with Hough Circle Transform."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return [], gray
    circles = np.round(circles[0]).astype(int)

    # Remove near-duplicate detections and keep larger circles first.
    circles = sorted(circles, key=lambda c: c[2], reverse=True)
    kept = []
    for x, y, r in circles:
        if all((x-kx)**2 + (y-ky)**2 > (0.65 * min(r, kr))**2
               for kx, ky, kr in kept):
            kept.append((int(x), int(y), int(r)))
    return kept, gray

uploaded = st.file_uploader("Upload a clear top-view photo of Indian coins", type=["jpg", "jpeg", "png"])

with st.sidebar:
    st.header("Detection settings")
    st.write("Start with the default values. Adjust them if some coins are missed or extra circles appear.")
    dp = st.slider("Accumulator resolution (dp)", 1.0, 2.0, 1.2, 0.1)
    min_dist = st.slider("Minimum distance between coin centres", 10, 150, 45, 5)
    param1 = st.slider("Edge threshold (param1)", 30, 250, 120, 5)
    param2 = st.slider("Circle sensitivity (param2)", 10, 100, 32, 1)
    min_radius = st.slider("Minimum coin radius (pixels)", 5, 100, 18, 1)
    max_radius = st.slider("Maximum coin radius (pixels)", 20, 250, 100, 1)

if uploaded:
    pil_image = Image.open(uploaded).convert("RGB")
    rgb = np.array(pil_image)

    st.markdown("### 1. Image preview")
    st.image(pil_image, caption="Uploaded coin image", use_container_width=True)

    if st.button("Detect coins", type="primary"):
        circles, gray = detect_coins(rgb, dp, min_dist, param1, param2, min_radius, max_radius)
        st.session_state["coin_circles"] = circles
        st.session_state["coin_rgb"] = rgb
        st.session_state["coin_filename"] = uploaded.name

    if "coin_circles" in st.session_state:
        circles = st.session_state["coin_circles"]
        rgb_saved = st.session_state["coin_rgb"]

        annotated = cv2.cvtColor(rgb_saved.copy(), cv2.COLOR_RGB2BGR)
        for idx, (x, y, r) in enumerate(circles, start=1):
            cv2.circle(annotated, (x, y), r, (0, 200, 0), 2)
            cv2.circle(annotated, (x, y), 3, (0, 0, 255), -1)
            cv2.putText(annotated, str(idx), (x - 8, y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        st.markdown("### 2. Detection result")
        left, right = st.columns([2, 1])
        with left:
            st.image(annotated, caption="Detected coin candidates (numbered circles)", use_container_width=True)
        with right:
            st.metric("Detected circles", len(circles))
            st.info("Check the marked image. If a circle is missing or incorrectly detected, adjust the settings and detect again.")

        st.markdown("### 3. Confirm each denomination")
        st.write(
            "The prototype detects circular objects automatically. Select the denomination for each detected coin "
            "to confirm the result. This avoids pretending that circle size alone can reliably distinguish every Indian coin."
        )

        if circles:
            rows = []
            cols = st.columns(2)
            for i, (x, y, r) in enumerate(circles):
                with cols[i % 2]:
                    st.markdown(f"**Coin candidate {i+1}**")
                    st.caption(f"Centre: ({x}, {y}) px · Estimated radius: {r} px")
                    denomination = st.selectbox(
                        f"Confirm value for coin {i+1}",
                        DENOMINATIONS,
                        index=0,
                        format_func=lambda v: f"₹{v}",
                        key=f"denom_{i}_{len(circles)}"
                    )
                    rows.append({
                        "Coin": i + 1,
                        "Denomination (₹)": denomination,
                        "Radius (pixels)": r,
                        "Diameter (pixels)": 2 * r
                    })

            df = pd.DataFrame(rows)
            total_coins = len(df)
            total_value = int(df["Denomination (₹)"].sum())
            counts = df["Denomination (₹)"].value_counts().reindex(DENOMINATIONS, fill_value=0)

            st.markdown("### 4. Coin analytics")
            m1, m2 = st.columns(2)
            m1.metric("Total coins", total_coins)
            m2.metric("Confirmed total value", f"₹{total_value}")

            summary = pd.DataFrame({
                "Denomination": [f"₹{d}" for d in DENOMINATIONS],
                "Quantity": [int(counts[d]) for d in DENOMINATIONS],
                "Subtotal (₹)": [int(counts[d] * d) for d in DENOMINATIONS],
            })
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Build a downloadable Excel workbook in memory.
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:
                summary.to_excel(writer, sheet_name="Summary", index=False)
                df.to_excel(writer, sheet_name="Detected Coins", index=False)
                pd.DataFrame([{
                    "Image": st.session_state.get("coin_filename", ""),
                    "Generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Total coins": total_coins,
                    "Total value (₹)": total_value,
                    "Note": "Denominations were confirmed by the user."
                }]).to_excel(writer, sheet_name="Session", index=False)

            st.download_button(
                "⬇️ Download Excel report",
                data=output.getvalue(),
                file_name="monetavision_coin_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        else:
            st.warning("No circles were detected. Try a brighter, sharper image with coins separated from one another.")
else:
    st.info("Upload a photo to begin. For best results, place coins flat, separated, and fully visible on a plain surface.")
    st.markdown("""
    **Prototype workflow**
    1. Upload a coin photo.
    2. OpenCV converts it to grayscale and smooths image noise.
    3. Hough Circle Transform detects circular coin candidates.
    4. Confirm each denomination.
    5. The dashboard counts coins, calculates the total and exports an Excel report.
    """)

st.divider()
st.caption("Prototype note: This version detects circles and supports user-confirmed denomination labels. It is not a certified currency verifier. Overlapping coins, shadows, unusual angles and reflective surfaces can reduce detection accuracy.")