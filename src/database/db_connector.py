"""
src/database/db_connector.py
============================
MySQL connection wrapper.

Responsibilities
----------------
* Open a persistent PyMySQL connection from config/config.yaml credentials.
* Execute schema.sql at startup (CREATE TABLE IF NOT EXISTS — idempotent).
* Expose parameterised INSERT / SELECT / UPDATE methods.
* Reconnect automatically on OperationalError with exponential backoff
  (1 s -> 2 s -> 4 s, max 3 attempts).

Usage
-----
    from src.database.db_connector import DBConnector
    db = DBConnector.from_config("config/config.yaml")
    last_id = db.execute_insert(
        "INSERT INTO footfall_logs (zone, direction, track_id, camera_id, created_at)"
        " VALUES (%s, %s, %s, %s, %s)",
        ("aisle_1", "entry", 7, "cam_01", datetime.utcnow()),
    )
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

try:
    import pymysql
    import pymysql.cursors
    _PYMYSQL_AVAILABLE = True
except ImportError:
    _PYMYSQL_AVAILABLE = False
    logger.warning(
        "pymysql not installed — database writes are disabled.  "
        "Run: pip install pymysql"
    )


# ---------------------------------------------------------------------------
# DBConnector
# ---------------------------------------------------------------------------

class DBConnector:
    """
    Thin wrapper around a PyMySQL connection with retry logic.

    Parameters
    ----------
    host, port, database, user, password : str / int
        MySQL credentials.
    schema_path : str
        Path to schema.sql executed once at startup.
    max_retries : int
        Number of reconnect attempts on OperationalError (default 3).
    """

    _RETRY_BASE_S = 1.0   # first retry delay; doubles each attempt

    def __init__(
        self,
        host: str,
        port: int,
        database: str,
        user: str,
        password: str,
        schema_path: str = "src/database/schema.sql",
        max_retries: int = 3,
    ) -> None:
        self._host      = host
        self._port      = int(port)
        self._database  = database
        self._user      = user
        self._password  = password
        self._schema_path = Path(schema_path)
        self._max_retries = max_retries
        self._conn: Optional[Any] = None

        self._connect()
        self._run_schema()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: str = "config/config.yaml",
        schema_path: str = "src/database/schema.sql",
    ) -> "DBConnector":
        """Factory: build a DBConnector from config/config.yaml."""
        cfg = yaml.safe_load(Path(config_path).read_text())
        return cls(
            host=cfg["db_host"],
            port=int(cfg.get("db_port", 3306)),
            database=cfg["db_name"],
            user=cfg["db_user"],
            password=cfg["db_password"],
            schema_path=schema_path,
        )

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Open (or re-open) the MySQL connection with retry + backoff."""
        if not _PYMYSQL_AVAILABLE:
            return

        delay = self._RETRY_BASE_S
        for attempt in range(1, self._max_retries + 1):
            try:
                self._conn = pymysql.connect(
                    host=self._host,
                    port=self._port,
                    database=self._database,
                    user=self._user,
                    password=self._password,
                    charset="utf8mb4",
                    cursorclass=pymysql.cursors.DictCursor,
                    autocommit=True,
                    connect_timeout=10,
                )
                logger.info(
                    "DBConnector: connected to %s:%d/%s",
                    self._host, self._port, self._database,
                )
                return
            except pymysql.OperationalError as exc:
                logger.warning(
                    "DBConnector: connection attempt %d/%d failed: %s",
                    attempt, self._max_retries, exc,
                )
                if attempt < self._max_retries:
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise ConnectionError(
                        f"DBConnector: could not connect to MySQL after "
                        f"{self._max_retries} attempts."
                    ) from exc

    def _ensure_connected(self) -> None:
        """Ping the connection; reconnect if it dropped."""
        if not _PYMYSQL_AVAILABLE or self._conn is None:
            return
        try:
            self._conn.ping(reconnect=True)
        except Exception:
            logger.warning("DBConnector: ping failed — reconnecting …")
            self._connect()

    def _run_schema(self) -> None:
        """Execute schema.sql to create tables if they do not exist."""
        if not _PYMYSQL_AVAILABLE or self._conn is None:
            return
        if not self._schema_path.exists():
            logger.error(
                "DBConnector: schema file not found at '%s'", self._schema_path
            )
            return
        sql_text = self._schema_path.read_text()
        # Split on semicolons; skip blank or comment-only statements
        statements = [
            s.strip() for s in sql_text.split(";")
            if s.strip() and not s.strip().startswith("--")
        ]
        with self._conn.cursor() as cur:
            for stmt in statements:
                try:
                    cur.execute(stmt)
                except pymysql.Error as exc:
                    logger.error(
                        "DBConnector: schema statement failed: %s\n  SQL: %.120s",
                        exc, stmt,
                    )
        logger.info("DBConnector: schema applied from '%s'", self._schema_path)

    # ------------------------------------------------------------------
    # Public query methods
    # ------------------------------------------------------------------

    def execute_insert(self, sql: str, params: tuple) -> int:
        """
        Execute a parameterised INSERT.

        Returns
        -------
        int
            lastrowid of the inserted row, or -1 when DB is unavailable.
        """
        if not _PYMYSQL_AVAILABLE or self._conn is None:
            return -1
        self._ensure_connected()
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, params)
            return self._conn.insert_id()
        except pymysql.OperationalError as exc:
            logger.error("DBConnector.execute_insert OperationalError: %s", exc)
            self._connect()
            return -1
        except pymysql.Error as exc:
            logger.error("DBConnector.execute_insert error: %s", exc)
            return -1

    def execute_select(self, sql: str, params: tuple = ()) -> List[Dict]:
        """
        Execute a parameterised SELECT.

        Returns
        -------
        list[dict]
            Rows as dictionaries (DictCursor), or [] when DB is unavailable.
        """
        if not _PYMYSQL_AVAILABLE or self._conn is None:
            return []
        self._ensure_connected()
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()
        except pymysql.Error as exc:
            logger.error("DBConnector.execute_select error: %s", exc)
            return []

    def execute_update(self, sql: str, params: tuple) -> int:
        """
        Execute a parameterised UPDATE or DELETE.

        Returns
        -------
        int
            rowcount, or -1 when DB is unavailable.
        """
        if not _PYMYSQL_AVAILABLE or self._conn is None:
            return -1
        self._ensure_connected()
        try:
            with self._conn.cursor() as cur:
                cur.execute(sql, params)
            return cur.rowcount
        except pymysql.OperationalError as exc:
            logger.error("DBConnector.execute_update OperationalError: %s", exc)
            self._connect()
            return -1
        except pymysql.Error as exc:
            logger.error("DBConnector.execute_update error: %s", exc)
            return -1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying connection."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
            logger.info("DBConnector: connection closed.")

    def __enter__(self) -> "DBConnector":
        return self

    def __exit__(self, *_) -> None:
        self.close()