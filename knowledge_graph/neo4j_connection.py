"""Neo4j AuraDB connection utilities for the Hybrid-RAG project."""

import os
import sys
from pathlib import Path
from typing import Optional

import certifi
from dotenv import load_dotenv

# Configure the CA bundle before the Neo4j driver is imported.
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError


# This file lives in <Hybrid-RAG>/knowledge_graph, so the project root is
# its parent directory. Load the same .env used by app.py.
PROJECT_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_DIR / ".env"

load_dotenv(ENV_FILE)

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def validate_configuration() -> None:
    """Raise a clear error when required Neo4j settings are missing."""
    missing = [
        name
        for name, value in (
            ("NEO4J_URI", NEO4J_URI),
            ("NEO4J_USERNAME", NEO4J_USERNAME),
            ("NEO4J_PASSWORD", NEO4J_PASSWORD),
        )
        if not value
    ]

    if missing:
        raise ValueError(
            "Missing Neo4j environment variable(s) in "
            f"{ENV_FILE}: {', '.join(missing)}"
        )


def create_connection():
    """Create and return a Neo4j driver.

    The caller is responsible for closing the returned driver.
    """
    validate_configuration()

    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
    )


def verify_connection(driver) -> bool:
    """Check that the driver can reach and authenticate with Neo4j."""
    driver.verify_connectivity()
    return True


def run_test_query(driver) -> dict:
    """Run a harmless read-only query and return its result."""
    query = """
    RETURN
        'Neo4j AuraDB Connected' AS message,
        1 AS test_result,
        datetime() AS server_time
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        record = session.run(query).single()

    if record is None:
        raise RuntimeError("Neo4j test query returned no result.")

    return {
        "message": record["message"],
        "test_result": record["test_result"],
        "server_time": str(record["server_time"]),
        "database": NEO4J_DATABASE,
    }


def close_connection(driver) -> None:
    """Close a driver if one was created."""
    if driver is not None:
        driver.close()
