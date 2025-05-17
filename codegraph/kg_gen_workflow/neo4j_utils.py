"""neo4j_utils.py
Utility helpers for establishing robust Neo4j driver connections across the
CodeGraph code-base.

All modules should import and use `get_neo4j_driver` instead of duplicating
fallback logic.
"""
from __future__ import annotations

import os
import logging
from typing import Optional

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable

logger = logging.getLogger(__name__)

__all__ = ["get_neo4j_driver"]


def _try(uri: str, user: str, pwd: str, timeout: int = 200) -> Driver:
    """Attempt to create a driver and run a lightweight connectivity probe."""
    drv: Driver = GraphDatabase.driver(uri, auth=(user, pwd), max_connection_lifetime=timeout)
    with drv.session() as s:
        s.run("RETURN 1").single()
    return drv


def get_neo4j_driver(
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    *,
    timeout: int = 200,
) -> Optional[Driver]:
    """Return a Neo4j driver with automatic *routing→bolt→bolt+ssc* fallback.

    Parameters
    ----------
    uri, user, password
        If not provided, values are read from the environment variables
        `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`.
    timeout
        `max_connection_lifetime` passed to the driver.
    """

    uri = uri or os.getenv("NEO4J_URI")
    user = user or os.getenv("NEO4J_USER")
    password = password or os.getenv("NEO4J_PASSWORD")

    if not all([uri, user, password]):
        logger.error("Missing Neo4j connection parameters.")
        return None

    try:
        return _try(uri, user, password, timeout)
    except ServiceUnavailable as exc:
        if "routing" in str(exc) and uri.startswith("neo4j"):
            # Fallback to direct bolt scheme
            bolt_uri = uri.replace("neo4j", "bolt", 1)
            logger.warning(
                "Routing table lookup failed; retrying with direct Bolt URI → %s", bolt_uri
            )
            try:
                return _try(bolt_uri, user, password, timeout)
            except Exception as exc2:
                logger.error("Bolt URI connection failed: %s", exc2)
                # Self-signed certificate fallback
                if any(term in str(exc2).upper() for term in ("CERT", "SSL")):
                    ssc_uri = bolt_uri.replace("bolt+s://", "bolt+ssc://")
                    logger.warning("Attempting self-signed SSL connection → %s", ssc_uri)
                    try:
                        return _try(ssc_uri, user, password, timeout)
                    except Exception as exc3:
                        logger.error("bolt+ssc fallback failed: %s", exc3)
        # Other errors bubble up
        logger.error("ServiceUnavailable when connecting to Neo4j: %s", exc)
        return None
    except Exception as exc:
        logger.error("Unexpected error creating Neo4j driver: %s", exc)
        return None 