"""Main menu for the LiMu Helios terminal interface."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from core.profiles import PROFILES, Profile

MENU_ITEMS: tuple[tuple[str, str], ...] = (
    ("1", "Chat - talk to Helios"),
    ("2", "Code - write code, save it in data/code and run it"),
    ("3", "Low - fastest, smallest context, least memory"),
    ("4", "Efficient - balanced quality and memory (default)"),
    ("5", "Max - long context and long answers, most memory"),
    ("6", "Status - show system, model and runtime details"),
    ("7", "Exit - unload the model and quit"),
)

MENU_CHOICES: dict[str, str] = {
    "1": "chat",
    "chat": "chat",
    "2": "code",
    "code": "code",
    "3": "low",
    "low": "low",
    "4": "efficient",
    "efficient": "efficient",
    "5": "max",
    "max": "max",
    "6": "status",
    "status": "status",
    "7": "exit",
    "exit": "exit",
    "q": "exit",
}


def profile_label(profile: Profile) -> str:
    return (
        f"{profile.name}: context {profile.context_length} tokens, max answer {profile.max_tokens} tokens, "
        f"{profile.retrieval_top_k} sources, history {profile.max_history_messages} messages"
    )


def print_main_menu(console: Console, current_profile: Profile, model_ready: bool) -> None:
    table = Table(title="Main menu", show_header=False, box=None, padding=(0, 1))
    table.add_column("Key", style="bold cyan", width=3)
    table.add_column("Option")
    for key, label in MENU_ITEMS:
        table.add_row(key, label)
    console.print(table)
    console.print(
        f"Active profile: {current_profile.name} - {profile_label(current_profile)}",
        style="bold",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )
    status = "model loaded" if model_ready else "model not loaded"
    console.print(
        f"Status: {status}. Type /menu inside Chat or Code to come back here, or /exit to quit.",
        style="dim",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )


__all__ = ["MENU_CHOICES", "MENU_ITEMS", "PROFILES", "print_main_menu", "profile_label"]
