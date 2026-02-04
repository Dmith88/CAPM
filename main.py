"""Main entry point for CAPM analysis app."""

from __future__ import annotations

from ui import launch_ui
import matplotlib.pyplot as plt


def main():
    try:
        launch_ui()
    except KeyboardInterrupt:
        # Allow clean exit if user hits Ctrl+C while the GUI is open.
        plt.close("all")
        print("Interrupted by user; GUI closed.")


if __name__ == "__main__":
    main()
