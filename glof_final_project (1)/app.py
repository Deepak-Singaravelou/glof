import streamlit as st
from PIL import Image
import io
import json
from contextlib import contextmanager

from auth import create_user, verify_user
from db import init_db, SessionLocal, Record
from detection import process_image
from risk import risk_score, is_high_risk, risk_level
from audio_alert import generate_alert_bytes, play_with_pygame

import plotly.graph_objects as go
import pandas as pd

st.set_page_config(page_title="GLOF Early Warning System", layout="wide")


# ---------------- DB SESSION ----------------
@contextmanager
def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------- AUTH UI ----------------
def show_auth():
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        st.subheader("Login")
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")

        if st.button("Login"):
            ok, res = verify_user(u, p)
            if ok:
                st.session_state["user"] = {"id": res.id, "username": res.username}
                st.success(f"Logged in as {res.username}")
                st.rerun()
            else:
                st.error(str(res))

    with tab_register:
        st.subheader("Register")
        u2 = st.text_input("New username")
        p2 = st.text_input("New password", type="password")

        if st.button("Create account"):
            ok, msg = create_user(u2, p2)
            st.success(msg) if ok else st.error(msg)


# ---------------- MAIN APP ----------------
def main_app():
    st.title("❄️ GLOF Early Warning System")
    st.caption("YOLO + OpenCV • Area Detection • Risk Classification • Alerts")

    col1, col2 = st.columns(2)

    # Upload
    with col1:
        img_file = st.file_uploader("Upload Glacier Image", type=["jpg", "png", "jpeg"])
        analyze = st.button("Analyze")

    # User info
    user = st.session_state["user"]
    with col2:
        st.success(f"Logged in as **{user['username']}**")

    # -------- ANALYSIS --------
    if analyze and img_file is not None:
        image = Image.open(img_file).convert("RGB")
        res = process_image(image)

        # Previous data
        with get_session() as db:
            prev = db.query(Record).filter(
                Record.user_id == user["id"]
            ).order_by(Record.created_at.desc()).first()

            prev_ratio = prev.glacier_area_ratio if prev else None

        # Risk
        score = risk_score(res["mask_area_ratio"], prev_ratio)
        level = risk_level(score)
        high = is_high_risk(score)

        # Display
        st.subheader("Detection Result")
        st.write("Method:", res["method"].upper())
        st.image(io.BytesIO(res["overlay_png"]), use_container_width=True)

        colA, colB, colC = st.columns(3)
        colA.metric("Image Size", f"{res['width']} × {res['height']}")
        colB.metric("Glacier Area (px)", f"{res['mask_area_px']:,}")
        colC.metric("Area %", f"{res['mask_area_ratio']*100:.2f}%")

        # Risk UI
        st.metric("Risk Score", f"{score:.1f}", delta=level)

        if level == "HIGH":
            st.error("⚠️ HIGH RISK DETECTED!")
        elif level == "MEDIUM":
            st.warning("⚠️ MEDIUM RISK")
        else:
            st.success("✅ LOW RISK")

        # Audio alert
        if high:
            wav_bytes = generate_alert_bytes()
            play_with_pygame(wav_bytes)
            st.audio(wav_bytes)

        # Save
        rec = Record(
            user_id=user["id"],
            filename=img_file.name,
            width=res["width"],
            height=res["height"],
            glacier_area_px=res["mask_area_px"],
            glacier_area_ratio=res["mask_area_ratio"],
            risk_score=score,
            overlay_png=res["overlay_png"],
            meta=json.dumps({"method": res["method"]})
        )

        with get_session() as db:
            db.add(rec)
            db.commit()

        st.success("Record saved successfully!")

    # -------- HISTORY --------
    with get_session() as db:
        rows = db.query(Record).filter(
            Record.user_id == user["id"]
        ).order_by(Record.created_at.asc()).all()

    if rows:
        st.subheader("📈 Trend Analysis")

        df = pd.DataFrame([{
            "time": r.created_at,
            "area_ratio": r.glacier_area_ratio,
            "risk": r.risk_score
        } for r in rows])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["time"], y=df["area_ratio"], name="Area"))
        fig.add_trace(go.Scatter(x=df["time"], y=df["risk"], name="Risk"))

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.sort_values("time", ascending=False))

    else:
        st.info("No data yet. Upload image to begin.")


# ---------------- ENTRY ----------------
init_db()

if "user" not in st.session_state:
    show_auth()
else:
    if st.button("Logout"):
        st.session_state.pop("user", None)
        st.rerun()

    main_app()