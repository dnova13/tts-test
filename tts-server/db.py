"""작업 목록 (SQLite). API 서버와 워커가 같은 파일을 쓴다.

상태: queued(대기) → running(학습 중) → done(완료) | failed(실패) | canceled(취소)
      done 뒤 보관 기간이 지나면 expired(만료, 모델 zip 삭제)
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager

import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id        TEXT PRIMARY KEY,        -- 추측할 수 없는 UUID
    owner     TEXT NOT NULL,           -- 지금은 'me'. 공개할 때 사용자 ID
    name      TEXT NOT NULL,           -- 화면에 보일 이름
    status    TEXT NOT NULL,
    step      TEXT NOT NULL DEFAULT '',  -- 학습 단계 (1A, sovits, gpt ...)
    detail    TEXT NOT NULL DEFAULT '',  -- 단계 설명
    error     TEXT NOT NULL DEFAULT '',
    warnings  TEXT NOT NULL DEFAULT '',
    clips     INTEGER NOT NULL DEFAULT 0,
    seconds   REAL NOT NULL DEFAULT 0,
    language  TEXT NOT NULL DEFAULT 'ko',  -- 녹음 언어 (ko, ja, en)
    percent   REAL NOT NULL DEFAULT 0,     -- 전체 진행률 추정 (0~100)
    attempts  INTEGER NOT NULL DEFAULT 0,
    cancel    INTEGER NOT NULL DEFAULT 0,
    created   REAL NOT NULL,
    started   REAL,
    finished  REAL
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created);
"""


@contextmanager
def connect():
    settings.HOME.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: 트랜잭션을 직접 연다 (BEGIN IMMEDIATE로 작업 가져가기를 원자적으로)
    con = sqlite3.connect(settings.DB_PATH, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def init() -> None:
    with connect() as con:
        con.execute("PRAGMA journal_mode=WAL")  # API가 읽는 동안 워커가 쓸 수 있게
        con.executescript(SCHEMA)
        # 언어 칸이 생기기 전에 만든 DB에 칸을 더한다 (그 작업들은 한국어)
        cols = {r["name"] for r in con.execute("PRAGMA table_info(jobs)")}
        if "language" not in cols:
            con.execute("ALTER TABLE jobs ADD COLUMN language TEXT NOT NULL DEFAULT 'ko'")
        if "percent" not in cols:
            con.execute("ALTER TABLE jobs ADD COLUMN percent REAL NOT NULL DEFAULT 0")


def create(job_id: str, name: str, clips: int, seconds: float, warnings: str, language: str) -> None:
    with connect() as con:
        con.execute(
            "INSERT INTO jobs (id, owner, name, status, clips, seconds, warnings, language, created)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, settings.OWNER, name, "queued", clips, seconds, warnings, language, time.time()),
        )


def get(job_id: str, owner: str = settings.OWNER) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
        return _with_position(con, dict(row)) if row else None


def list_jobs(owner: str = settings.OWNER) -> list[dict]:
    with connect() as con:
        rows = con.execute("SELECT * FROM jobs WHERE owner=? ORDER BY created DESC", (owner,)).fetchall()
        return [_with_position(con, dict(r)) for r in rows]


def _with_position(con, job: dict) -> dict:
    """대기 순번: 나보다 먼저 올라와 아직 안 끝난 작업 수 (학습 중인 것 포함)."""
    if job["status"] == "queued":
        job["ahead"] = con.execute(
            "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running') AND created < ?", (job["created"],)
        ).fetchone()[0]
    else:
        job["ahead"] = 0
    return job


def update(job_id: str, **fields) -> None:
    keys = ", ".join(f"{k}=?" for k in fields)
    with connect() as con:
        con.execute(f"UPDATE jobs SET {keys} WHERE id=?", (*fields.values(), job_id))


def add_warnings(job_id: str, warnings: list[str]) -> None:
    """학습 중에 생긴 경고를 더한다 (같은 문장은 한 번만)."""
    with connect() as con:
        row = con.execute("SELECT warnings FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return
        have = [w for w in row["warnings"].split("\n") if w]
        merged = have + [w for w in warnings if w not in have]
        con.execute("UPDATE jobs SET warnings=? WHERE id=?", ("\n".join(merged), job_id))


def claim_next() -> dict | None:
    """가장 먼저 올라온 대기 작업 하나를 '학습 중'으로 바꿔 가져간다 (워커 전용)."""
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        if row is None:
            con.execute("COMMIT")
            return None
        con.execute(
            "UPDATE jobs SET status='running', step='', detail='', error='', percent=0, started=?, attempts=attempts+1"
            " WHERE id=?",
            (time.time(), row["id"]),
        )
        con.execute("COMMIT")
        return dict(row)


def recover_interrupted() -> list[str]:
    """워커가 시작할 때: '학습 중'으로 남은 작업은 서버가 도중에 꺼진 것이다.
    다시 시도할 수 있으면 대기 맨 앞으로(원래 올린 시각 그대로), 너무 많이 실패했으면 실패로."""
    with connect() as con:
        rows = con.execute("SELECT id, attempts, cancel FROM jobs WHERE status='running'").fetchall()
        for r in rows:
            if r["cancel"]:
                con.execute("UPDATE jobs SET status='canceled', finished=? WHERE id=?", (time.time(), r["id"]))
            elif r["attempts"] >= settings.MAX_ATTEMPTS:
                con.execute("UPDATE jobs SET status='failed', error=?, finished=? WHERE id=?",
                            ("학습 도중 서버가 여러 번 멈췄습니다", time.time(), r["id"]))
            else:
                con.execute("UPDATE jobs SET status='queued', step='', detail='', percent=0 WHERE id=?", (r["id"],))
        return [r["id"] for r in rows]


def is_cancel_requested(job_id: str) -> bool:
    with connect() as con:
        row = con.execute("SELECT cancel FROM jobs WHERE id=?", (job_id,)).fetchone()
        return bool(row and row["cancel"])


def recent_done(limit: int = 5) -> list[dict]:
    """최근 완료 작업의 학습 시간과 녹음 길이 (예상 시간 계산용, 모든 사용자 것)."""
    with connect() as con:
        rows = con.execute(
            "SELECT started, finished, seconds FROM jobs WHERE status IN ('done','expired') AND started IS NOT NULL"
            " AND finished IS NOT NULL AND seconds > 0 ORDER BY finished DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


def expired_before(cutoff: float) -> list[str]:
    with connect() as con:
        rows = con.execute("SELECT id FROM jobs WHERE status='done' AND finished < ?", (cutoff,)).fetchall()
        return [r["id"] for r in rows]


def delete(job_id: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM jobs WHERE id=?", (job_id,))
