"""Streaming and non-streaming response rendering."""

from __future__ import annotations

from rich.console import Console

from core.engine import ChatResult, EngineError, HeliosEngine
from terminal.formatting import print_sources


def format_generation_stats(result: ChatResult) -> str:
    metrics = result.metrics
    parts = [
        f"{metrics.completion_tokens} completion tokens ({metrics.token_source})",
        f"{metrics.tokens_per_second:.1f} tok/s",
        f"{metrics.seconds:.2f} s",
    ]
    if result.retrieval_seconds is not None:
        parts.append(f"retrieval {result.retrieval_seconds:.2f} s")
    parts.append(f"{len(result.sources)} local source(s)")
    return "[Helios: " + " | ".join(parts) + "]"


def render_response(
    console: Console,
    engine: HeliosEngine,
    user_text: str,
    *,
    show_sources: bool | None = None,
    stream: bool | None = None,
) -> ChatResult:
    """Generate and print one response. Raises EngineError/InferenceError on failure."""
    display_sources = engine.config.ui.show_sources if show_sources is None else show_sources
    use_stream = engine.config.ui.stream if stream is None else stream
    result: ChatResult | None = None
    if use_stream:
        first = True
        for event in engine.chat_stream(user_text):
            if event.kind == "token":
                if first:
                    first = False
                console.print(event.token, end="", markup=False, highlight=False, soft_wrap=True)
            elif event.kind == "done":
                result = event.result
        console.print("")
    else:
        result = engine.chat(user_text)
        console.print(result.text, markup=False, highlight=False, soft_wrap=True)
        console.print("")
    if result is None:
        raise EngineError("The model did not return a final result.")
    console.print(format_generation_stats(result), style="dim", markup=False, highlight=False)
    if display_sources and result.sources:
        console.print("")
        print_sources(console, result.sources, show_preview=False)
    return result
