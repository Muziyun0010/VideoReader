"""Bounded local cache of browse results and shared request pacing."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
import video_reader as vr

TTL={"home":25,"popular":60,"search":60,"related":90,"uploads":90,
     "detail":180,"comments":60,"danmaku":120}


class Restricted(vr.VideoError):
    """An explicit platform access restriction."""


@contextmanager
def _db():
    p=Path(os.environ.get("VIDEO_READER_BROWSE_CACHE") or
           Path(__file__).resolve().parent/".bilibili-actions/browse.sqlite3")
    p.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(str(p),timeout=5)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS response (key TEXT PRIMARY KEY, saved REAL, expires REAL, body TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS gate (id INTEGER PRIMARY KEY, next_request REAL, blocked_until REAL)")
        db.execute("INSERT OR IGNORE INTO gate VALUES (1,0,0)")
        db.commit()
        yield db
        db.commit()
    finally:
        db.close()


def key(scope,*args):
    return hashlib.sha256(json.dumps([scope,*args],ensure_ascii=False,
                    separators=(",",":"),sort_keys=True).encode()).hexdigest()


def get(k):
    now=time.time()
    with _db() as db:
        row=db.execute("SELECT saved,body FROM response WHERE key=? AND expires>?",(k,now)).fetchone()
        if row:
            data=json.loads(row[1])
            data["cache"]={"hit":True,"age_seconds":round(max(0,now-row[0]),1)}
            return data
    return None


def put(k,mode,data):
    now=time.time()
    body=json.dumps(data,ensure_ascii=False,separators=(",",":"))
    if len(body.encode("utf-8"))>1024**2:
        return
    with _db() as db:
        db.execute("DELETE FROM response WHERE expires<=?",(now,))
        db.execute("INSERT OR REPLACE INTO response VALUES (?,?,?,?)",(k,now,now+TTL[mode],body))
        db.execute("DELETE FROM response WHERE key IN (SELECT key FROM response ORDER BY saved DESC LIMIT -1 OFFSET 128)")


def before_request():
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")
        now=time.time()
        next_request,blocked=db.execute("SELECT next_request,blocked_until FROM gate WHERE id=1").fetchone()
        if blocked>now:
            raise Restricted("Bilibili recently restricted access. Cached results remain available; complete site verification before requesting more.")
        wait=max(0,next_request-now)
        if wait>3:
            raise vr.VideoError("Bilibili browse requests are busy; avoid parallel requests.")
        db.execute("UPDATE gate SET next_request=? WHERE id=1",(now+wait+.75,))
    if wait:
        time.sleep(wait)
    with _db() as db:
        if db.execute("SELECT blocked_until FROM gate WHERE id=1").fetchone()[0]>time.time():
            raise Restricted("Bilibili browsing is paused after an explicit access restriction.")


def restrict(message,seconds=60):
    with _db() as db:
        db.execute("UPDATE gate SET blocked_until=max(blocked_until,?) WHERE id=1",
                   (time.time()+seconds,))
    raise Restricted(message)
