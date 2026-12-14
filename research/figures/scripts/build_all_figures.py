"""One-command deterministic regeneration for all paper figures."""

from __future__ import annotations

from figure_common import prepare_all_data
import plot_method_architecture
import plot_dataset_partition
import plot_training_diagnostics
import plot_quality_efficiency
import plot_break_even
import validate_figures


def main() -> None:
    prepare_all_data()
    plot_method_architecture.main()
    plot_dataset_partition.main()
    plot_training_diagnostics.main()
    plot_quality_efficiency.main()
    plot_break_even.main()
    validate_figures.main()
    print("PASS: regenerated Figure 1, Figure 2, Figure 3, Figure 4A, Figure 4B, and Figure 5")


if __name__ == "__main__": main()

