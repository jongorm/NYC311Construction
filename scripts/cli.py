#!/usr/bin/env python3
"""Interactive REPL for testing the DOB chatbot."""

import asyncio
import logging
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table


def main():
    logging.basicConfig(level=logging.WARNING)
    console = Console()

    console.print(
        Panel.fit(
            "[bold cyan]NYC DOB Construction Compliance Chatbot[/bold cyan]\n"
            "Ask about construction permits, complaints, violations,\n"
            "after-hours work, sidewalk sheds, and more.\n\n"
            "Type [bold]quit[/bold] or [bold]exit[/bold] to leave.",
            title="DOB Chatbot",
        )
    )

    from dob_chatbot.graph.build import build_graph

    graph = build_graph()
    thread_id = str(uuid.uuid4())

    async def run_query(user_input: str) -> None:
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "is_in_scope": None,
                "scope_reason": None,
                "citations": [],
                "turn_count": 0,
            },
            config={"configurable": {"thread_id": thread_id}},
        )

        # Find the final AI response
        response_text = ""
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                response_text = msg.content
                break

        if response_text:
            console.print()
            console.print(Markdown(response_text))
        else:
            console.print("\n[yellow]No response generated.[/yellow]")

        # Show citations if any
        citations = result.get("citations", [])
        if citations:
            table = Table(title="Citations", show_lines=True)
            table.add_column("Type", style="cyan")
            table.add_column("Identifier", style="green")
            table.add_column("Source", style="dim")
            for c in citations:
                table.add_row(c.kind, c.identifier, c.source_url)
            console.print(table)

        # Show scope info
        in_scope = result.get("is_in_scope")
        if in_scope is False:
            console.print("[dim]Query was out of scope.[/dim]")

        console.print()

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("[bold cyan]Thinking...[/bold cyan]"):
            asyncio.run(run_query(user_input))


if __name__ == "__main__":
    main()
