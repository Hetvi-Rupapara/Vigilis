"""
Vigilis — LFW-Powered Police Surveillance
Streamlit frontend (calls Python modules directly, no FastAPI needed)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import numpy as np
import cv2
from PIL import Image
from datetime import datetime
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vigilis — CCTV Recognition",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load models once ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading face recognition models…")
def load_services():
    from src.models.embedding_generator import EmbeddingGenerator
    from src.data.face_extractor import FaceExtractor
    from src.matching.faiss_index import FAISSIndex

    # Ensure required directories exist (important for cloud deployment)
    Path("data/processed/watchlist").mkdir(parents=True, exist_ok=True)
    Path("data/processed/watchlist/images").mkdir(parents=True, exist_ok=True)

    gen = EmbeddingGenerator()
    ext = FaceExtractor()
    fi  = FAISSIndex()

    index_path = Path("data/processed/watchlist/faiss_index.bin")
    if index_path.exists():
        fi.load_index(str(index_path))
    else:
        fi.create_index()

    return gen, ext, fi

gen, ext, fi = load_services()

SIMILARITY_THRESHOLD = 0.5
ALERT_CONFIDENCE     = 0.7

# ── Session-state DB (in-memory, resets on restart) ──────────────────────────
if "detections" not in st.session_state:
    st.session_state.detections = []   # list of dicts
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "watchlist" not in st.session_state:
    # Seed from saved watchlist.npy
    wl_path = Path("data/processed/watchlist/watchlist.npy")
    if wl_path.exists():
        wl = np.load(wl_path, allow_pickle=True).item()
        st.session_state.watchlist = [
            {"name": n, "alias": "", "risk_level": "medium",
             "description": "LFW benchmark identity", "added": datetime.now()}
            for n in wl.keys()
        ]
    else:
        st.session_state.watchlist = []


# ── Helpers ───────────────────────────────────────────────────────────────────
def search_watchlist(embedding):
    if fi.index is None or fi.index.ntotal == 0:
        return None
    dists, _, metas = fi.search(embedding.reshape(1, -1), k=1)
    d    = float(dists[0][0])
    sim  = 1 - (d ** 2) / 2
    meta = metas[0][0]
    if sim >= SIMILARITY_THRESHOLD and meta:
        return {"person_name": meta.get("name", "Unknown"), "confidence": sim}
    return None


def process_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None, []

    faces   = ext.extract_faces_from_image(img)
    results = []
    for face_data in faces:
        emb   = gen.generate_embedding(face_data["face"])
        match = search_watchlist(emb)
        results.append({
            "bbox":       face_data["bbox"],
            "det_conf":   float(face_data["confidence"]),
            "match":      match,
        })

    # Save to session
    for r in results:
        entry = {
            "timestamp":  datetime.now(),
            "match":      r["match"]["person_name"] if r["match"] else None,
            "confidence": r["match"]["confidence"]   if r["match"] else None,
            "det_conf":   r["det_conf"],
        }
        st.session_state.detections.append(entry)
        if r["match"] and r["match"]["confidence"] >= ALERT_CONFIDENCE:
            st.session_state.alerts.append({
                "timestamp": datetime.now(),
                "message":   f"Suspect {r['match']['person_name'].replace('_',' ')} detected",
                "severity":  "high",
                "read":      False,
            })

    return img, results


def add_to_watchlist(name, alias, risk_level, description, photo_bytes):
    nparr  = np.frombuffer(photo_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    faces  = ext.extract_faces_from_image(img_cv)
    if not faces:
        return False, "No face detected in the photo. Upload a clear, front-facing photo."

    emb = gen.generate_embedding(faces[0]["face"])

    upload_dir = Path("data/processed/watchlist/images")
    upload_dir.mkdir(parents=True, exist_ok=True)
    img_path = upload_dir / f"{name.replace(' ','_')}.jpg"
    cv2.imwrite(str(img_path), img_cv)

    fi.add_embeddings(
        emb.reshape(1, -1).astype(np.float32),
        [{"name": name, "image_path": str(img_path)}],
        normalize=True,
    )
    fi.save_index("data/processed/watchlist/faiss_index.bin")

    st.session_state.watchlist.append({
        "name": name, "alias": alias, "risk_level": risk_level,
        "description": description, "added": datetime.now(),
    })
    return True, "Added successfully"


# ── Sidebar nav ───────────────────────────────────────────────────────────────
RISK_COLORS = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}

st.sidebar.title("🔍 Vigilis")
st.sidebar.caption("CCTV Recognition System")

unread = sum(1 for a in st.session_state.alerts if not a["read"])
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Detection", "Watchlist", f"Alerts ({unread} new)"],
    label_visibility="collapsed",
)
page = page.split(" (")[0]  # strip badge

st.sidebar.markdown("---")
st.sidebar.success("● API Online")


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.title("Dashboard")

    total_det   = len(st.session_state.detections)
    total_alerts= len(st.session_state.alerts)
    unread_al   = sum(1 for a in st.session_state.alerts if not a["read"])
    matched     = [d for d in st.session_state.detections if d["match"]]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Detections",   total_det)
    c2.metric("Total Alerts",       total_alerts)
    c3.metric("Unread Alerts",      unread_al)
    c4.metric("Suspect Matches",    len(matched))

    st.markdown("---")
    st.subheader("Top Suspects")
    if matched:
        from collections import Counter
        counts = Counter(d["match"] for d in matched)
        for name, cnt in counts.most_common(10):
            st.write(f"**{name.replace('_',' ')}** — {cnt} detection(s)")
    else:
        st.info("No suspect matches yet. Upload images in Detection.")

    st.markdown("---")
    st.subheader("Recent Detections")
    if st.session_state.detections:
        import pandas as pd
        rows = [
            {
                "Time":       d["timestamp"].strftime("%H:%M:%S"),
                "Match":      (d["match"] or "—").replace("_", " "),
                "Confidence": f"{d['confidence']*100:.1f}%" if d["confidence"] else "—",
                "Det. Conf":  f"{d['det_conf']*100:.1f}%",
            }
            for d in reversed(st.session_state.detections[-20:])
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No detections yet.")


# ══════════════════════════════════════════════════════════════════════════════
# DETECTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Detection":
    st.title("Face Detection")

    col_upload, col_result = st.columns(2)

    with col_upload:
        st.subheader("Upload Image")
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded:
            st.image(uploaded, use_container_width=True)
            if st.button("Detect Faces", type="primary", use_container_width=True):
                with st.spinner("Processing…"):
                    img_cv, results = process_image(uploaded.read())

                with col_result:
                    st.subheader("Results")
                    if not results:
                        st.warning("No faces detected in this image.")
                    else:
                        st.success(f"{len(results)} face(s) detected")
                        for i, r in enumerate(results):
                            with st.container(border=True):
                                st.caption(f"Face {i+1} — detection confidence: {r['det_conf']*100:.1f}%")
                                if r["match"]:
                                    st.success(f"✓ IDENTIFIED: **{r['match']['person_name'].replace('_',' ')}**")
                                    st.write(f"Confidence: **{r['match']['confidence']*100:.1f}%**")
                                else:
                                    st.info("No watchlist match")
        else:
            with col_result:
                st.subheader("Results")
                st.caption("Upload an image and click Detect Faces")


# ══════════════════════════════════════════════════════════════════════════════
# WATCHLIST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Watchlist":
    st.title("Watchlist")

    with st.expander("➕ Add New Entry", expanded=False):
        with st.form("add_entry"):
            c1, c2 = st.columns(2)
            name       = c1.text_input("Full Name *")
            alias      = c2.text_input("Alias")
            risk_level = st.selectbox("Risk Level", ["low", "medium", "high", "critical"], index=1)
            description= st.text_area("Description")
            photo      = st.file_uploader("Photo * (used for face matching)", type=["jpg","jpeg","png","webp"])
            if photo:
                st.image(photo, width=120)
            submitted = st.form_submit_button("Add to Watchlist", type="primary")

        if submitted:
            if not name:
                st.error("Name is required")
            elif not photo:
                st.error("Photo is required for face matching")
            else:
                ok, msg = add_to_watchlist(name, alias, risk_level, description, photo.read())
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.markdown("---")
    st.subheader(f"Entries ({len(st.session_state.watchlist)})")

    if not st.session_state.watchlist:
        st.info("Watchlist is empty.")
    else:
        for i, e in enumerate(st.session_state.watchlist):
            col_info, col_del = st.columns([6, 1])
            with col_info:
                icon = RISK_COLORS.get(e["risk_level"], "⚪")
                st.write(f"{icon} **{e['name'].replace('_',' ')}**"
                         + (f"  ·  *{e['alias']}*" if e.get('alias') else "")
                         + f"  ·  `{e['risk_level']}`")
            with col_del:
                if st.button("Remove", key=f"del_{i}"):
                    st.session_state.watchlist.pop(i)
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Alerts":
    st.title("Alerts")

    filter_opt = st.radio("Filter", ["All", "Unread", "Read"], horizontal=True)

    alerts = st.session_state.alerts
    if filter_opt == "Unread":
        alerts = [a for a in alerts if not a["read"]]
    elif filter_opt == "Read":
        alerts = [a for a in alerts if a["read"]]

    if not alerts:
        st.info("No alerts.")
    else:
        for i, a in enumerate(reversed(alerts)):
            real_i = len(st.session_state.alerts) - 1 - i
            with st.container(border=True):
                col_msg, col_btn = st.columns([5, 1])
                with col_msg:
                    badge = "🔴" if a["severity"] == "high" else "🟡"
                    st.write(f"{badge} {a['message']}")
                    st.caption(a["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
                               + ("" if a["read"] else "  · **NEW**"))
                with col_btn:
                    if not a["read"]:
                        if st.button("Mark read", key=f"read_{real_i}"):
                            st.session_state.alerts[real_i]["read"] = True
                            st.rerun()
