"""
Setup Database Script
Initialize database and create tables.
"""
import sys
from pathlib import Path

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from backend.database.db import init_db, get_db_context
from backend.database.models import WatchlistEntry, Detection, Alert


def create_sample_watchlist():
    """Create sample watchlist entries for testing."""
    print("\nCreating sample watchlist entries...")
    
    with get_db_context() as db:
        # Check if watchlist already has entries
        existing = db.query(WatchlistEntry).count()
        
        if existing > 0:
            print(f"Watchlist already has {existing} entries. Skipping...")
            return
        
        # Create sample suspects
        suspects = [
            {
                'name': 'John Doe',
                'alias': 'J.D.',
                'risk_level': 'high',
                'description': 'Suspect in robbery case #12345'
            },
            {
                'name': 'Jane Smith',
                'alias': 'JS',
                'risk_level': 'medium',
                'description': 'Person of interest in fraud investigation'
            },
            {
                'name': 'Bob Johnson',
                'risk_level': 'low',
                'description': 'Missing person case'
            }
        ]
        
        for suspect_data in suspects:
            suspect = WatchlistEntry(**suspect_data)
            db.add(suspect)
        
        db.commit()
        print(f"✓ Created {len(suspects)} sample watchlist entries")


def show_database_stats():
    """Show database statistics."""
    print("\n" + "="*60)
    print("Database Statistics")
    print("="*60)
    
    with get_db_context() as db:
        watchlist_count = db.query(WatchlistEntry).count()
        detection_count = db.query(Detection).count()
        alert_count = db.query(Alert).count()
        
        print(f"Watchlist entries: {watchlist_count}")
        print(f"Detections: {detection_count}")
        print(f"Alerts: {alert_count}")


def main():
    """Main function."""
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║         Database Setup - CCTV Facial Recognition          ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Initialize database
    print("\nInitializing database...")
    init_db()
    print("✓ Database initialized successfully")
    
    # Create sample data
    create_sample = input("\nCreate sample watchlist entries? (y/n): ").lower()
    if create_sample == 'y':
        create_sample_watchlist()
    
    # Show statistics
    show_database_stats()
    
    print("\n" + "="*60)
    print("✓ Database setup complete!")
    print("="*60)


if __name__ == "__main__":
    main()