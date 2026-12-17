"""Separate MySQL storage for explicitly fictional research questionnaires.

No migration, no patient-table write, no database connection until a route
needs it. Every read/write/delete includes the authenticated owner ID.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from contextlib import contextmanager
from flask import current_app

MAX_STATE_BYTES=160_000
STAGES={"screening","review","question","result","blocked","abstained","unavailable"}


class CaseStoreError(RuntimeError):
    pass


class CaseConflict(CaseStoreError):
    pass


def connection_settings(config):
    """Use explicit settings or the existing project's common DB_* / MYSQL_* keys."""
    explicit=config.get("RESEARCH_DB_CONFIG")
    if explicit is not None:
        if not isinstance(explicit,dict):
            raise CaseStoreError("Invalid research database configuration.")
        settings=dict(explicit)
    else:
        def pick(*keys):
            for k in keys:
                if k in config and config[k] is not None:return config[k]
                if k in os.environ:return os.environ[k]
            return None
        settings={
            "host":pick("DB_HOST","MYSQL_HOST") or "127.0.0.1",
            "port":pick("DB_PORT","MYSQL_PORT") or 3306,
            "user":pick("DB_USER","MYSQL_USER","DB_USERNAME","MYSQL_USERNAME"),
            "password":pick("DB_PASSWORD","MYSQL_PASSWORD","DB_PASS"),
            "database":pick("DB_NAME","DB_DATABASE","MYSQL_DATABASE","MYSQL_DB"),
        }
    if not settings.get("user") or not settings.get("database") or settings.get("password") is None:
        raise CaseStoreError("Set the existing MySQL credentials in RESEARCH_DB_CONFIG or DB_* settings.")
    try:
        settings["port"]=int(settings.get("port",3306))
    except (ValueError,TypeError):
        raise CaseStoreError("Invalid MySQL port.") from None
    settings.setdefault("host","127.0.0.1")
    settings.setdefault("connection_timeout",5)
    settings.setdefault("charset","utf8mb4")
    settings.setdefault("autocommit",False)
    return settings


def encode_state(state):
    if not isinstance(state,dict) or state.get("stage") not in STAGES:
        raise CaseStoreError("Invalid research case state.")
    try:
        raw=json.dumps(state,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        if len(raw.encode("utf-8"))>MAX_STATE_BYTES:
            raise CaseStoreError("Research case state is too large.")
        return raw
    except (TypeError,ValueError) as exc:
        raise CaseStoreError("Invalid research case state.") from exc


def owner_id(value):
    if isinstance(value,bool) or not re.fullmatch(r"[0-9]{1,20}",str(value)):
        raise CaseStoreError("Invalid owner.")
    n=int(value)
    if not 0<n<=2**64-1:raise CaseStoreError("Invalid owner.")
    return n


class ResearchCaseStore:
    def __init__(self, connection_factory=None):
        self.connection_factory=connection_factory or self._connect

    @staticmethod
    def _connect():
        import mysql.connector
        return mysql.connector.connect(**connection_settings(current_app.config))

    @contextmanager
    def _cursor(self,write=False):
        connection=None
        cursor=None
        try:
            connection=self.connection_factory()
            cursor=connection.cursor(dictionary=True)
            yield cursor
            if write:connection.commit()
        except CaseStoreError:
            if connection is not None:
                try:connection.rollback()
                except Exception:pass
            raise
        except Exception as exc:
            if connection is not None:
                try:connection.rollback()
                except Exception:pass
            # Never disclose credentials, SQL parameters or fictional text in UI.
            raise CaseStoreError("Research assessment storage is unavailable.") from exc
        finally:
            if cursor is not None:
                try:cursor.close()
                except Exception:pass
            if connection is not None:
                try:connection.close()
                except Exception:pass

    def create(self,owner,state):
        cid=uuid.uuid4().hex
        payload=encode_state(state)
        with self._cursor(write=True) as cur:
            cur.execute("INSERT INTO research_assessments (case_id,owner_user_id,stage,state_json,version) VALUES (%s,%s,%s,%s,1)",
                        (cid,owner_id(owner),state["stage"],payload))
        return cid

    def get(self,owner,cid):
        if not isinstance(cid,str) or not re.fullmatch(r"[0-9a-f]{32}",cid):return None
        with self._cursor() as cur:
            cur.execute("SELECT case_id,stage,state_json,version,created_at,updated_at FROM research_assessments WHERE owner_user_id=%s AND case_id=%s",
                        (owner_id(owner),cid))
            row=cur.fetchone()
        if not row:return None
        raw=row.pop("state_json")
        if isinstance(raw,bytes):raw=raw.decode("utf-8")
        if len(raw.encode("utf-8"))>MAX_STATE_BYTES:raise CaseStoreError("Invalid stored state.")
        try:state=json.loads(raw)
        except (ValueError,TypeError):raise CaseStoreError("Invalid stored state.") from None
        if not isinstance(state,dict) or state.get("stage")!=row["stage"] or row["stage"] not in STAGES:
            raise CaseStoreError("Invalid stored state.")
        row["state"]=state
        return row

    def list(self,owner):
        with self._cursor() as cur:
            cur.execute("SELECT case_id,stage,version,created_at,updated_at FROM research_assessments WHERE owner_user_id=%s ORDER BY updated_at DESC,case_id DESC LIMIT 50",
                        (owner_id(owner),))
            return cur.fetchall()

    def save(self,owner,cid,version,state):
        payload=encode_state(state)
        with self._cursor(write=True) as cur:
            cur.execute("UPDATE research_assessments SET stage=%s,state_json=%s,version=version+1 WHERE owner_user_id=%s AND case_id=%s AND version=%s",
                        (state["stage"],payload,owner_id(owner),cid,version))
            if cur.rowcount!=1:raise CaseConflict("This case was changed in another tab.")

    def delete(self,owner,cid,version):
        with self._cursor(write=True) as cur:
            cur.execute("DELETE FROM research_assessments WHERE owner_user_id=%s AND case_id=%s AND version=%s",
                        (owner_id(owner),cid,version))
            if cur.rowcount!=1:raise CaseConflict("This case was changed in another tab.")
