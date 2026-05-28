#!/usr/bin/env python3
"""CLI entry point for building the RAG vector store."""

import asyncio
import logging
import sys

from rich.console import Console
from rich.table import Table


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    console = Console()
    console.print("[bold]DOB Chatbot — RAG Ingestion[/bold]\n")

    from dob_chatbot.rag.ingest import run_ingestion

    summary = asyncio.run(run_ingestion())

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", style="green", justify="right")
    table.add_row("Raw documents loaded", str(summary.get("raw_documents", 0)))
    table.add_row("Chunks created", str(summary.get("chunks", 0)))
    table.add_row("Chunks stored/updated", str(summary.get("stored", 0)))
    table.add_row("Total in vector store", str(summary.get("total_in_store", 0)))
    console.print(table)

    if summary.get("chunks", 0) == 0:
        console.print("[red]Warning: No chunks were ingested. Check source URLs and network.[/red]")
        sys.exit(1)

    console.print("\n[green]Ingestion complete.[/green]")


if __name__ == "__main__":
    main()
