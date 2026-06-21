import click
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_response


@click.group()
def cli():
    """Persona-Adaptive Support Agent CLI"""
    pass


@cli.command()
@click.option("--data-dir", default="data", help="Folder containing KB files")
def ingest(data_dir):
    """Ingest documents in data directory into vector DB"""
    rp = LocalRAGPipeline()
    results = rp.ingest_folder(data_dir)
    click.echo("Ingested documents and chunk counts:")
    for k, v in results.items():
        click.echo(f"- {k}: {v} chunks")


@cli.command()
def chat():
    """Start a simple CLI chat loop"""
    rp = LocalRAGPipeline()
    click.echo("Persona-Adaptive Support Agent CLI. Type 'exit' to quit.")
    while True:
        query = click.prompt("User")
        if query.strip().lower() in ["exit", "quit"]:
            break
        retrieved = rp.retrieve(query)
        out = generate_response(query, retrieved)
        click.echo(f"\nDetected persona: {out['persona']['persona']} (confidence {out['persona']['confidence']})")
        click.echo("Retrieved sources:")
        for r in retrieved:
            click.echo(f" - {r['source']} (score={r['score']})")
        click.echo("\nResponse:\n")
        click.echo(out['response'])
        if out.get('escalated'):
            click.echo("\n--- ESCALATED: Handoff summary ---")
            click.echo(out.get('handoff_summary'))


if __name__ == "__main__":
    cli()
