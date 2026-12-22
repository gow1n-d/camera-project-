import sqlite3
import os
from datetime import datetime

class Database:
    def __init__(self, db_path='people.db'):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Create people table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    photo_path TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Create detections table for tracking locations
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER,
                    camera_location TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (person_id) REFERENCES people (id)
                )
            ''')

            conn.commit()

    def add_person(self, name, photo_path):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO people (name, photo_path) VALUES (?, ?)', (name, photo_path))
            person_id = cursor.lastrowid
            conn.commit()
            return person_id

    def get_person(self, person_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM people WHERE id = ?', (person_id,))
            return cursor.fetchone()

    def get_all_people(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, name, photo_path FROM people')
            return cursor.fetchall()

    def add_detection(self, person_id, camera_location):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO detections (person_id, camera_location) VALUES (?, ?)',
                         (person_id, camera_location))
            conn.commit()

    def get_last_seen_location(self, person_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT camera_location, timestamp
                FROM detections
                WHERE person_id = ?
                ORDER BY timestamp DESC
                LIMIT 1
            ''', (person_id,))
            result = cursor.fetchone()
            return result[0] if result else None

    def get_recent_detections(self, person_id, limit=10):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT camera_location, timestamp
                FROM detections
                WHERE person_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (person_id, limit))
            return cursor.fetchall()