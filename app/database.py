import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Two supported modes:
#
# 1. Cloud (recommended) — set DATABASE_URL to a managed Postgres instance
#    (Render, Railway, Supabase, etc. all provide one). The server then has
#    a public HTTPS address and a database that lives independently of any
#    single machine or Wi-Fi network — every patient login from anywhere
#    writes to the same permanent storage, and the admin dashboard always
#    reflects every patient's full history, not just whatever the phone
#    happens to still have in memory.
#
# 2. Local/offline fallback — if DATABASE_URL isn't set, fall back to the
#    original SQLite file under /data (docker-compose mounts that as a
#    named volume). Useful for local development, but the phone then needs
#    the server's LAN IP and has to be on the same Wi-Fi network.
_raw_url = os.getenv("DATABASE_URL", "").strip()

if _raw_url:
    # Some providers (Render, Railway, Heroku-style) hand out URLs starting
    # with "postgres://", which SQLAlchemy's psycopg2 driver rejects — it
    # wants "postgresql://". Normalize so either form works.
    if _raw_url.startswith("postgres://"):
        _raw_url = _raw_url.replace("postgres://", "postgresql://", 1)
    DATABASE_URL = _raw_url
    connect_args = {}
else:
    DB_PATH = os.getenv("DB_PATH", "/data/sessions.db")
    DATABASE_URL = f"sqlite:///{DB_PATH}"
    connect_args = {"check_same_thread": False}  # needed for SQLite + FastAPI's threadpool

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
