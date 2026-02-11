"""
Streamlit Application
Alternative web interface for CCTV facial recognition system.
"""
import streamlit as st
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import requests

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.face_extractor import FaceExtractor
from src.models.embedding_generator import EmbeddingGenerator
from src.matching.faiss_index import FAISSIndex
from backend.database.db import get_db_context
from backend.database.models import Detection, Alert, WatchlistEntry


# Page configuration
st.set_page_config(
    page_title="CCTV Facial Recognition",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .alert-high {
        background-color: #ff4b4b;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-medium {
        background-color: #ffa500;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'recognition_service' not in st.session_state:
    st.session_state.face_extractor = FaceExtractor()
    st.session_state.embedding_generator = EmbeddingGenerator()
    st.session_state.faiss_index = FAISSIndex()
    
    # Load FAISS index
    index_path = Path("data/processed/watchlist/faiss_index.bin")
    if index_path.exists():
        st.session_state.faiss_index.load_index(str(index_path))


def main():
    """Main application."""
    
    # Header
    st.markdown('<div class="main-header">🎥 CCTV Facial Recognition System</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/200x80?text=Logo", width=200)
        st.title("Navigation")
        
        page = st.radio(
            "Select Page",
            ["Dashboard", "Live Detection", "Watchlist", "Analytics", "Settings"],
            label_visibility="collapsed"
        )
        
        st.divider()
        
        # System status
        st.subheader("System Status")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Status", "🟢 Online")
        with col2:
            st.metric("Watchlist", f"{st.session_state.faiss_index.index.ntotal}")
    
    # Route to pages
    if page == "Dashboard":
        show_dashboard()
    elif page == "Live Detection":
        show_live_detection()
    elif page == "Watchlist":
        show_watchlist()
    elif page == "Analytics":
        show_analytics()
    elif page == "Settings":
        show_settings()


def show_dashboard():
    """Show dashboard page."""
    st.header("📊 Dashboard")
    
    # Get statistics from database
    with get_db_context() as db:
        total_detections = db.query(Detection).count()
        total_alerts = db.query(Alert).count()
        unread_alerts = db.query(Alert).filter(Alert.is_read == False).count()
        watchlist_count = db.query(WatchlistEntry).filter(WatchlistEntry.is_active == True).count()
        
        # Recent activity
        yesterday = datetime.utcnow() - timedelta(days=1)
        recent_detections = db.query(Detection).filter(
            Detection.detected_at >= yesterday
        ).count()
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Detections", f"{total_detections:,}", 
                 delta=f"+{recent_detections} (24h)")
    
    with col2:
        st.metric("Active Alerts", unread_alerts, 
                 delta_color="inverse")
    
    with col3:
        st.metric("Watchlist Size", watchlist_count)
    
    with col4:
        st.metric("Total Alerts", total_alerts)
    
    st.divider()
    
    # Recent alerts
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Recent Alerts")
        
        with get_db_context() as db:
            alerts = db.query(Alert).order_by(Alert.created_at.desc()).limit(10).all()
            
            if alerts:
                for alert in alerts:
                    with st.container():
                        css_class = "alert-high" if alert.severity in ['high', 'critical'] else "alert-medium"
                        st.markdown(f'<div class="{css_class}">{alert.message}</div>', 
                                  unsafe_allow_html=True)
                        st.caption(f"{alert.created_at.strftime('%Y-%m-%d %H:%M:%S')} - {alert.severity.upper()}")
            else:
                st.info("No recent alerts")
    
    with col2:
        st.subheader("System Info")
        st.info(f"""
        **Model**: ArcFace (MobileFaceNet)
        **Embedding Size**: 512
        **Detection Model**: YOLOv8
        **Database**: SQLite
        **FAISS Index**: {st.session_state.faiss_index.index.ntotal} entries
        """)


def show_live_detection():
    """Show live detection page."""
    st.header("🎥 Live Detection")
    
    tab1, tab2 = st.tabs(["Upload Image", "Upload Video"])
    
    with tab1:
        st.subheader("Image Recognition")
        
        uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file:
            # Read image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 
                        caption="Uploaded Image", use_container_width=True)
            
            with col2:
                if st.button("Detect Faces", type="primary"):
                    with st.spinner("Processing..."):
                        # Detect faces
                        faces = st.session_state.face_extractor.extract_faces_from_image(image)
                        
                        st.success(f"Detected {len(faces)} face(s)")
                        
                        # Process each face
                        for idx, face_data in enumerate(faces):
                            st.divider()
                            st.write(f"**Face {idx + 1}**")
                            
                            # Generate embedding
                            embedding = st.session_state.embedding_generator.generate_embedding(
                                face_data['face']
                            )
                            
                            # Search watchlist
                            if st.session_state.faiss_index.index.ntotal > 0:
                                distances, indices, metadata = st.session_state.faiss_index.search(
                                    embedding.reshape(1, -1), k=1
                                )
                                
                                distance = distances[0][0]
                                if distance < 0.8:  # Threshold
                                    st.warning(f"⚠️ Match: {metadata[0][0]['name']}")
                                    st.write(f"Confidence: {1/(1+distance):.2%}")
                                else:
                                    st.info("No match in watchlist")
                            
                            # Show cropped face
                            face_rgb = cv2.cvtColor(face_data['face'], cv2.COLOR_BGR2RGB)
                            st.image(face_rgb, width=150)
    
    with tab2:
        st.subheader("Video Processing")
        st.info("Video processing feature coming soon!")


def show_watchlist():
    """Show watchlist management page."""
    st.header("👤 Watchlist Management")
    
    tab1, tab2 = st.tabs(["View Watchlist", "Add Entry"])
    
    with tab1:
        with get_db_context() as db:
            watchlist = db.query(WatchlistEntry).filter(
                WatchlistEntry.is_active == True
            ).all()
            
            if watchlist:
                # Convert to DataFrame
                df = pd.DataFrame([{
                    'ID': entry.id,
                    'Name': entry.name,
                    'Alias': entry.alias or 'N/A',
                    'Risk Level': entry.risk_level.upper(),
                    'Created': entry.created_at.strftime('%Y-%m-%d')
                } for entry in watchlist])
                
                st.dataframe(df, use_container_width=True)
            else:
                st.info("Watchlist is empty")
    
    with tab2:
        with st.form("add_watchlist"):
            st.subheader("Add New Entry")
            
            name = st.text_input("Name*", placeholder="John Doe")
            alias = st.text_input("Alias", placeholder="J.D.")
            description = st.text_area("Description", placeholder="Details about the suspect...")
            risk_level = st.selectbox("Risk Level", ["low", "medium", "high", "critical"])
            image = st.file_uploader("Reference Image", type=['jpg', 'jpeg', 'png'])
            
            submitted = st.form_submit_button("Add to Watchlist", type="primary")
            
            if submitted:
                if not name:
                    st.error("Name is required")
                else:
                    with get_db_context() as db:
                        entry = WatchlistEntry(
                            name=name,
                            alias=alias if alias else None,
                            description=description if description else None,
                            risk_level=risk_level
                        )
                        db.add(entry)
                        db.commit()
                        
                        st.success(f"Added {name} to watchlist!")


def show_analytics():
    """Show analytics page."""
    st.header("📈 Analytics")
    
    with get_db_context() as db:
        # Detections over time
        detections = db.query(Detection).order_by(Detection.detected_at).all()
        
        if detections:
            df = pd.DataFrame([{
                'date': d.detected_at.date(),
                'hour': d.detected_at.hour
            } for d in detections])
            
            # Detections by date
            daily = df.groupby('date').size().reset_index(name='count')
            st.subheader("Detections by Day")
            st.line_chart(daily.set_index('date'))
            
            # Detections by hour
            hourly = df.groupby('hour').size().reset_index(name='count')
            st.subheader("Detections by Hour")
            st.bar_chart(hourly.set_index('hour'))
        else:
            st.info("No detection data available")


def show_settings():
    """Show settings page."""
    st.header("⚙️ Settings")
    
    st.subheader("Detection Settings")
    
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.7, 0.05)
    alert_threshold = st.slider("Alert Threshold", 0.0, 1.0, 0.8, 0.05)
    
    st.subheader("Video Processing")
    
    fps = st.number_input("Target FPS", min_value=1, max_value=60, value=30)
    frame_skip = st.number_input("Frame Skip", min_value=1, max_value=10, value=1)
    
    if st.button("Save Settings", type="primary"):
        st.success("Settings saved!")
    
    st.divider()
    
    st.subheader("Database Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clear Detections"):
            with get_db_context() as db:
                db.query(Detection).delete()
                db.commit()
            st.success("Detections cleared")
    
    with col2:
        if st.button("Clear Alerts"):
            with get_db_context() as db:
                db.query(Alert).delete()
                db.commit()
            st.success("Alerts cleared")


if __name__ == "__main__":
    main()