import time
from types import TracebackType
from typing import ClassVar, List, Self, Tuple

# --- Rich Integration (Optional) ---
try:
    from rich.console import Console
    _console = Console()
except ImportError:
    _console = None

_RICH_AVAILABLE = _console is not None

class Stopwatch:
    """
    A versatile stopwatch for benchmarking code, usable as a context manager
    or with manual start/stop/lap controls. Detects if 'rich' is installed
    for beautiful, colored output.

    You can change the default output templates for all instances like this:
    Stopwatch.ENTRY_TEMPLATE = "Starting {name}..."
    Stopwatch.EXIT_TEMPLATE = "Task completed in {elapsed_time}."

    To disable rich output (if installed), set:
    Stopwatch.USE_RICH = False
    
    To reset them to the defaults, call Stopwatch.reset_templates().
    """
    # --- Default Templates (used for resetting) ---
    _DEFAULT_ENTRY_TEMPLATE_RICH = "[bold magenta]{name}[/bold magenta]..."
    _DEFAULT_EXIT_TEMPLATE_RICH = "[bold magenta]{name}[/bold magenta]: [bold green]{elapsed_time}[/bold green]"
    _DEFAULT_ENTRY_TEMPLATE_PLAIN = "{name}..."
    _DEFAULT_EXIT_TEMPLATE_PLAIN = "{name}: {elapsed_time}"

    # --- Class Attributes for Custom Output ---
    # Choose the correct default template based on whether 'rich' is available.
    _DEFAULT_ENTRY_TEMPLATE = _DEFAULT_ENTRY_TEMPLATE_RICH if _RICH_AVAILABLE else _DEFAULT_ENTRY_TEMPLATE_PLAIN
    _DEFAULT_EXIT_TEMPLATE = _DEFAULT_EXIT_TEMPLATE_RICH if _RICH_AVAILABLE else _DEFAULT_EXIT_TEMPLATE_PLAIN

    ENTRY_TEMPLATE: ClassVar[str] = _DEFAULT_ENTRY_TEMPLATE
    EXIT_TEMPLATE: ClassVar[str] = _DEFAULT_EXIT_TEMPLATE
    USE_RICH: ClassVar[bool] = _RICH_AVAILABLE

    @classmethod
    def reset_templates(cls) -> None:
        """Resets the entry and exit templates to their original default values."""
        # These existing public attributes are mutable templates with uppercase API names.
        cls.ENTRY_TEMPLATE = cls._DEFAULT_ENTRY_TEMPLATE  # pyright: ignore[reportConstantRedefinition]
        cls.EXIT_TEMPLATE = cls._DEFAULT_EXIT_TEMPLATE  # pyright: ignore[reportConstantRedefinition]

    @staticmethod
    def format_time(t: float) -> str:
        """Formats a duration in seconds into a human-readable string."""
        if t < 1.0: return f"{t * 1000:.2f}ms"
        if t < 60: return f"{t:.2f}s"
        parts: list[str] = []
        mins, secs = divmod(t, 60)
        hrs, mins = divmod(mins, 60)
        if hrs > 0: parts.append(f"{int(hrs)}h")
        if mins > 0: parts.append(f"{int(mins)}m")
        if round(secs) > 0: parts.append(f"{int(round(secs))}s")
        if not parts: return "0s"
        return " ".join(parts)

    def __init__(self, name: str | None = None, show_entry: bool | None = None, show_exit: bool | None = None) -> None:
        """
        Initializes the Stopwatch.
        
        Args:
            name (str, optional): The name of the task being timed. Defaults to None.
            show_entry (bool, optional): Explicitly set whether to show the entry message.
                                       If None, it defaults to True if a name is provided.
            show_exit (bool, optional): Explicitly set whether to show the exit message.
                                      If None, it defaults to True if a name is provided.
        """
        self.name = name
        self._start_time = 0.0
        self._stop_time = 0.0
        self._elapsed = 0.0
        self._laps: List[Tuple[str, float, float]] = []
        self._last_lap_time = 0.0
        self._is_running = False
        
        if show_entry is None:
            self.show_entry = bool(self.name)
        else:
            self.show_entry = show_entry

        if show_exit is None:
            self.show_exit = bool(self.name)
        else:
            self.show_exit = show_exit

    def _log(self, message: str) -> None:
        """Prints a message, using rich if available and enabled."""
        if Stopwatch.USE_RICH and _RICH_AVAILABLE and _console is not None:
            _console.print(message)
        else:
            print(message)

    # --- Control Methods ---
    def start(self) -> None:
        """Starts or resumes the stopwatch."""
        if not self._is_running:
            self._start_time = time.perf_counter()
            self._is_running = True
    
    def stop(self) -> None:
        """Stops or pauses the stopwatch, accumulating elapsed time."""
        if self._is_running:
            self._stop_time = time.perf_counter()
            self._elapsed += self._stop_time - self._start_time
            self._is_running = False

    def reset(self) -> None:
        """Resets the stopwatch to zero."""
        self._elapsed = 0.0
        self._laps = []
        self._last_lap_time = 0.0
        self._is_running = False

    def lap(self, description: str = "Lap") -> float:
        """Records a lap, storing both the split time and total elapsed time."""
        total_time = self.total_seconds
        split_time = total_time - self._last_lap_time
        self._laps.append((description, split_time, total_time))
        self._last_lap_time = total_time
        return total_time

    def show_laps(self, title: str = "\nLaps recorded:") -> None:
        """Displays all recorded lap information in a formatted list."""
        if not self._laps:
            return
            
        if title:
            self._log(title)
            
        for desc, split, total in self._laps:
            f_split = Stopwatch.format_time(split)
            f_total = Stopwatch.format_time(total)
            
            if Stopwatch.USE_RICH and _RICH_AVAILABLE:
                # Add some rich markup for pretty printing
                message = f"- [cyan]{desc}[/cyan] took [bold]{f_split}[/bold] ([dim]{f_total} elapsed[/dim])"
            else:
                message = f"- {desc} took {f_split} ({f_total} elapsed)"
                
            self._log(message)

    # --- Properties ---
    @property
    def is_running(self) -> bool:
        """Returns True if the stopwatch is currently running."""
        return self._is_running
        
    @property
    def laps(self) -> List[Tuple[str, float, float]]:
        """
        Returns a list of recorded laps.
        Each lap is a tuple: (description, split_time_seconds, total_time_seconds)
        """
        return self._laps

    @property
    def total_seconds(self) -> float:
        """Gets the total elapsed time in seconds."""
        if self._is_running:
            return self._elapsed + (time.perf_counter() - self._start_time)
        return self._elapsed

    @property
    def total_minutes(self) -> float:
        """Gets the total elapsed time in minutes."""
        return self.total_seconds / 60.0

    @property
    def total_hours(self) -> float:
        """Gets the total elapsed time in hours."""
        return self.total_seconds / 3600.0
        
    @property
    def total_milliseconds(self) -> float:
        """Gets the total elapsed time in milliseconds."""
        return self.total_seconds * 1000.0

    # --- Dunder Methods ---
    def __str__(self) -> str:
        """Returns a smartly formatted string of the elapsed time."""
        return Stopwatch.format_time(self.total_seconds)

    def __repr__(self) -> str:
        """Returns an unambiguous string representation for developers."""
        status = "Running" if self.is_running else "Stopped"
        return f"Stopwatch(name='{self.name}', elapsed={self.total_seconds:.4f}s, status='{status}')"

    def __enter__(self) -> Self:
        """Starts the stopwatch when entering the 'with' block."""
        if self.show_entry and self.name:
            self._log(Stopwatch.ENTRY_TEMPLATE.format(name=self.name))
        self.reset()
        self.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None,
    ) -> None:
        """Stops the stopwatch and prints the elapsed time."""
        self.stop()
        if self.show_exit:
            output = Stopwatch.EXIT_TEMPLATE.format(
                name=self.name or "[Unnamed]",
                elapsed_time=str(self)
            )
            self._log(output)

# --- Example Usage ---
if __name__ == "__main__":
    print("--- Example 1: Advanced Context Manager with Laps ---")
    with Stopwatch("File Processing") as s:
        time.sleep(0.2)
        s.lap("Read file")
        time.sleep(0.3)
        s.lap("Process data")
        time.sleep(0.1)
    
    # The new, simpler way to show lap details!
    s.show_laps()

    print("\n" + "="*30 + "\n")
    
    print("--- Example 2: Manual Start/Stop Control ---")
    timer = Stopwatch(name="Manual Timer")
    timer.start()
    time.sleep(0.4)
    timer.lap("First part done")
    timer.stop()
    print(f"Stopped at: {timer}")
    timer.start() # Resume
    time.sleep(0.3)
    timer.stop()
    print(f"Final time: {timer}")
    timer.show_laps()
    print(f"Developer view: {repr(timer)}")

    print("\n" + "="*30 + "\n")

    print("--- Example 3: Simple 'Fire and Forget' Use Cases ---")
    print("\nTiming a block with automatic start/end prints:")
    with Stopwatch("Simple Task"):
        time.sleep(0.25)

    print("\nTiming an unnamed block (silent by default):")
    with Stopwatch():
        time.sleep(0.35)
        
    print("\nForcing an unnamed block to show exit message:")
    with Stopwatch(show_exit=True):
        time.sleep(0.35)

    print("\nCompletely silent timing (useful for capturing the object without output):")
    with Stopwatch("Silent Task", show_entry=False, show_exit=False) as silent_timer:
        time.sleep(0.15)
    print(f"The silent task took {silent_timer.total_milliseconds:.0f}ms.")

    print("\n" + "="*30 + "\n")

    print("--- Example 4: Customizing Output Templates ---")
    
    print("\nSetting a custom exit template with [brackets]:")
    Stopwatch.EXIT_TEMPLATE = "-> {name} [completed] in {elapsed_time}. Phew!"
    with Stopwatch("Heavy Lifting"):
        time.sleep(0.2)
        
    print("\nSetting both entry and exit templates:")
    Stopwatch.ENTRY_TEMPLATE = "Get ready for {name}! ✨"
    Stopwatch.EXIT_TEMPLATE = "And that's a wrap for {name}! Total time: {elapsed_time}."
    with Stopwatch("The Grand Finale"):
        time.sleep(0.3)
        
    print("\nResetting templates to default:")
    Stopwatch.reset_templates()
    with Stopwatch("Back to Basics"):
        time.sleep(0.1)

    print("\n" + "="*30 + "\n")
    
    print("--- Example 5: Rich Colored Output ---")
    if not _RICH_AVAILABLE:
        print("(Skipping rich examples, library not installed.)")
    else:
        print("\nRich output is enabled by default if the library is installed:")
        with Stopwatch("Colorful Task"):
            time.sleep(0.25)
        
        print("\nDisabling rich output globally:")
        Stopwatch.USE_RICH = False
        with Stopwatch("Plain Task"):
            time.sleep(0.25)
            
        print("\nRe-enabling rich output:")
        Stopwatch.USE_RICH = True
        with Stopwatch("Colorful Again"):
            time.sleep(0.25)

