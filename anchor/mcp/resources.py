from pathlib import Path

def _read_file(path: str):
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        raise ValueError(f"File not found: {path}")

def load_resources() -> None:
    from .server import mcp
    if mcp is None:
        raise RuntimeError("MCP server not initialized; cannot register resources.")
    @mcp.resource("anchor://plan_format.md")
    def plan_format() -> str:
        """Documentation of format of a plan for agentic applications."""
        return _read_file(Path(__file__).parent / "api" / "prompts" / "plan_format_short.md")

    @mcp.resource("anchor://expr_syntax.md")
    def expr_syntax() -> str:
        """Documentation of the expression syntax used in plans, e.g., guards, pre-/post-conditions."""
        return _read_file(Path(__file__).parent / "api" / "prompts" / "expr_syntax_short.md")
