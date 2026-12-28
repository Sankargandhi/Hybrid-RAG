"""Run from the Hybrid-RAG project root:
    python -m knowledge_graph.test_neo4j_connection
"""

from neo4j.exceptions import Neo4jError

from knowledge_graph.neo4j_connection import (
    create_connection,
    verify_connection,
    run_test_query,
    close_connection,
)


def main() -> int:
    driver = None

    print("=" * 60)
    print("HYBRID-RAG - NEO4J AURADB CONNECTION TEST")
    print("=" * 60)

    try:
        print("\n[1/3] Creating Neo4j driver...")
        driver = create_connection()
        print("Driver created.")

        print("\n[2/3] Verifying connectivity and authentication...")
        verify_connection(driver)
        print("Connection established successfully.")

        print("\n[3/3] Executing read-only test query...")
        result = run_test_query(driver)

        print("\nConnection test result")
        print("-" * 45)
        print(f"Message     : {result['message']}")
        print(f"Test result : {result['test_result']}")
        print(f"Database    : {result['database']}")
        print(f"Server time : {result['server_time']}")
        print("-" * 45)
        print("\nSUCCESS: Hybrid-RAG can connect to Neo4j AuraDB.")
        return 0

    except Exception as exc:
        print("\nFAILED: Neo4j connection test did not complete.")
        print(f"Error type : {type(exc).__name__}")
        print(f"Error      : {exc}")
        print(
            "\nCheck that the NEO4J_URI, NEO4J_USERNAME, "
            "NEO4J_PASSWORD and NEO4J_DATABASE values in the "
            "Hybrid-RAG root .env file match your existing AuraDB."
        )
        return 1

    finally:
        close_connection(driver)
        if driver is not None:
            print("\nNeo4j driver closed.")


if __name__ == "__main__":
    raise SystemExit(main())
