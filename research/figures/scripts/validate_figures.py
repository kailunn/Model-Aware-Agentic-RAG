"""Validate generated data, vector structure, and raster resolution."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from figure_common import DATA_DIR, PDF_DIR, PNG_DIR, SVG_DIR, sha256


STEMS = (
    "figure1_method_architecture",
    "figure2_dataset_partition",
    "figure3_training_diagnostics",
    "figure4a_f1_vs_latency",
    "figure4b_f1_vs_retrieval",
    "figure5_break_even",
)


def main() -> None:
    checks: list[str] = []
    output_hashes: dict[str, str] = {}
    for stem in STEMS:
        svg, pdf, png = SVG_DIR/f"{stem}.svg", PDF_DIR/f"{stem}.pdf", PNG_DIR/f"{stem}.png"
        for path in (svg,pdf,png):
            if not path.is_file() or path.stat().st_size < 1000:
                raise RuntimeError(f"Missing or implausibly small output: {path}")
            output_hashes[str(path.relative_to(DATA_DIR.parent))] = sha256(path)
        svg_text=svg.read_text(encoding="utf-8")
        if "<image" in svg_text or "data:image" in svg_text:
            raise RuntimeError(f"Raster image embedded in SVG: {svg}")
        if "<path" not in svg_text or "<text" not in svg_text:
            raise RuntimeError(f"SVG lacks editable vector/text primitives: {svg}")
        if not pdf.read_bytes().startswith(b"%PDF"):
            raise RuntimeError(f"Invalid PDF header: {pdf}")
        with Image.open(png) as image:
            if image.width < 3000 or image.height < 1500:
                raise RuntimeError(f"PNG resolution is below publication target: {png} {image.size}")
        checks.append(f"{stem}: SVG native vector/text, one PDF, high-resolution PNG")
    required_data = (
        "training_history.csv", "model_test_summary.csv", "calibration_costs.csv",
        "break_even_curves.csv", "break_even_results.csv", "dataset_counts.csv",
        "dataset_count_verification.json", "formal_test_verification.json",
        "source_artifact_hashes.json", "figure1_architecture_config.json",
    )
    for name in required_data:
        if not (DATA_DIR/name).is_file():
            raise RuntimeError(f"Missing derived provenance data: {name}")
    report={
        "status":"PASS", "numbered_figures":5, "rendered_outputs":len(STEMS),
        "formats_per_output":["svg","pdf","png"],
        "vector_artwork_contains_embedded_raster":False,
        "minimum_png_dimensions":[3000,1500], "checks":checks,
        "output_sha256": output_hashes,
    }
    (DATA_DIR/"figure_validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("PASS: figure files, vector structure, raster resolution, and provenance data validated")


if __name__ == "__main__": main()

