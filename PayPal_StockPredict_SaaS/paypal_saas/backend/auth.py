"""
backend/auth.py — SQLite-based authentication with bcrypt hashing
"""
import sqlite3, os, hashlib, secrets

DB_PATH = os.path.join(os.path.dirname(__file__), 'database.db')


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                name     TEXT NOT NULL,
                email    TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created  DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}${h}"


def verify_password(password: str, hashed: str) -> bool:
    try:
        salt, h = hashed.split('$', 1)
        return hashlib.sha256((salt + password).encode()).hexdigest() == h
    except Exception:
        return False


def register_user(name: str, email: str, password: str) -> dict:
    init_db()
    try:
        with get_conn() as conn:
            conn.execute(
                'INSERT INTO users (name, email, password) VALUES (?, ?, ?)',
                (name, email, hash_password(password))
            )
            conn.commit()
        return {'success': True, 'message': 'User registered successfully'}
    except sqlite3.IntegrityError:
        return {'success': False, 'message': 'Email already registered'}


def login_user(email: str, password: str) -> dict:
    init_db()
    with get_conn() as conn:
        row = conn.execute('SELECT * FROM users WHERE email=?', (email,)).fetchone()
    if not row:
        return {'success': False, 'message': 'User not found'}
    if not verify_password(password, row['password']):
        return {'success': False, 'message': 'Incorrect password'}
    return {'success': True, 'message': 'Login successful', 'name': row['name'], 'email': row['email']}
