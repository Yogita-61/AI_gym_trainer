"""
auth.py  —  Simple user authentication (JSON-based, no external DB needed)
"""
import json
import os
from datetime import datetime
from werkzeug.security import check_password_hash, generate_password_hash

USERS_FILE = os.path.join(os.path.dirname(__file__), "hybrid_trainer", "data", "users.json")


def _load():
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w") as f:
            json.dump({}, f)
    with open(USERS_FILE) as f:
        return json.load(f)


def _save(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def _verify_password(stored_password: str, password: str) -> bool:
    """Support old SHA-256 records while new accounts use salted Werkzeug hashes."""
    if not stored_password:
        return False
    if stored_password.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(stored_password, password)

    # Legacy compatibility for older users.json files created by this project.
    import hashlib
    return stored_password == hashlib.sha256(password.encode()).hexdigest()


def register(username: str, password: str, name: str, goal: str) -> tuple[bool, str]:
    users = _load()
    username = username.strip().lower()
    if not username or not password or not name:
        return False, "All fields are required."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if username in users:
        return False, "Username already exists."
    users[username] = {
        "name":       name.strip(),
        "goal":       goal,
        "password":   generate_password_hash(password),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save(users)
    return True, "Account created successfully!"


def login(username: str, password: str) -> tuple[bool, str, dict]:
    users = _load()
    username = username.strip().lower()
    user = users.get(username)
    if not user or not _verify_password(user.get("password", ""), password):
        return False, "Invalid username or password.", {}
    if not user["password"].startswith(("pbkdf2:", "scrypt:")):
        user["password"] = generate_password_hash(password)
        _save(users)
    return True, "Welcome back!", {
        "username": username,
        "name":     user["name"],
        "goal":     user["goal"],
    }


def get_user(username: str) -> dict | None:
    return _load().get(username.lower())


def update_goal(username: str, goal: str):
    users = _load()
    if username in users:
        users[username]["goal"] = goal
        _save(users)
