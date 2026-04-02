
from passlib.context import CryptContext
from sqlalchemy.exc import IntegrityError
from db import SessionLocal, User, init_db
from contextlib import contextmanager

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

@contextmanager
def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_user(username: str, password: str):
    init_db()
    with get_session() as db:
        user = User(username=username, password_hash=pwd_context.hash(password))
        db.add(user)
        try:
            db.commit()
            return True, "User created"
        except IntegrityError:
            db.rollback()
            return False, "Username already exists"

def verify_user(username: str, password: str):
    init_db()
    with get_session() as db:
        user = db.query(User).filter(User.username == username).first()
        if not user:
            return False, "User not found"
        if pwd_context.verify(password, user.password_hash):
            return True, user
        return False, "Invalid password"
