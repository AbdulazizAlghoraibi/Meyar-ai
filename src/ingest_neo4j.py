"""
Meyar Neo4j Ingestion Script
==============================
Builds the knowledge graph from the CUAD dataset CSV.
Creates Contract → Clause relationships with category metadata.

Usage:
    python -m src.ingest_neo4j
"""

import os
import sys
import pandas as pd
from neo4j import GraphDatabase
from tqdm import tqdm


def ingest_to_neo4j(
    csv_path: str = "data/master_clauses_cleaned.csv",
    uri: str = None,
    user: str = None,
    password: str = None,
):
    """
    Ingest CUAD clauses into Neo4j as a knowledge graph.

    Graph Schema:
        (:Contract {id}) -[:CONTAINS {category}]-> (:Clause {id, category, text})
    """
    uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = user or os.getenv("NEO4J_USER", "neo4j")
    password = password or os.getenv("NEO4J_PASSWORD", "meyar_password")

    if not os.path.exists(csv_path):
        print(f"[Error] CSV not found: {csv_path}")
        sys.exit(1)

    # Load data
    print(f"[1/4] Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    text_cols = [
        col for col in df.columns
        if "-Answer" not in col and col != "Filename"
    ]
    print(f"  → {len(df)} contracts, {len(text_cols)} clause categories")

    # Connect
    print(f"[2/4] Connecting to Neo4j at {uri}...")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    # Verify connection
    try:
        driver.verify_connectivity()
        print("  → Connected successfully")
    except Exception as e:
        print(f"  → Connection failed: {e}")
        sys.exit(1)

    # Clear existing data (optional fresh start)
    print("[3/4] Clearing existing graph data...")
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

    # Ingest
    print("[4/4] Ingesting contracts and clauses...")
    total_clauses = 0

    with driver.session() as session:
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Contracts"):
            contract_id = str(row["Filename"])

            # Create contract node
            session.run(
                "MERGE (c:Contract {id: $id})",
                id=contract_id,
            )

            # Create clause nodes and relationships
            for category in text_cols:
                clause_text = str(row[category])
                if clause_text == "nan" or len(clause_text.strip()) < 10:
                    continue

                clause_id = f"{contract_id}_{category}"
                session.run(
                    """
                    MATCH (con:Contract {id: $contract_id})
                    MERGE (cl:Clause {id: $clause_id})
                    SET cl.category = $category,
                        cl.text = $text
                    MERGE (con)-[:CONTAINS {type: $category}]->(cl)
                    """,
                    contract_id=contract_id,
                    clause_id=clause_id,
                    category=category,
                    text=clause_text[:2000],  # Truncate to prevent oversize
                )
                total_clauses += 1

    # Summary
    with driver.session() as session:
        contract_count = session.run(
            "MATCH (c:Contract) RETURN count(c) AS n"
        ).single()["n"]
        clause_count = session.run(
            "MATCH (c:Clause) RETURN count(c) AS n"
        ).single()["n"]
        rel_count = session.run(
            "MATCH ()-[r:CONTAINS]->() RETURN count(r) AS n"
        ).single()["n"]

    driver.close()

    print("\n" + "=" * 50)
    print("  ✅ Neo4j Ingestion Complete")
    print("=" * 50)
    print(f"  Contracts:     {contract_count:,}")
    print(f"  Clauses:       {clause_count:,}")
    print(f"  Relationships: {rel_count:,}")
    print("=" * 50)


if __name__ == "__main__":
    ingest_to_neo4j()
