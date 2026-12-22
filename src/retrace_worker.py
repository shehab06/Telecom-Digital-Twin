"""Isolated main-thread GPU worker for selective What-If ray tracing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.simulator import load_simulation_context, trace_cells_for_earfcn


def run_retrace_worker(
    cells_path: Path,
    out_dir: Path,
    batch_size: int = 32,
    rt_overrides: dict[str, Any] | None = None,
    config_path: Path | None = None,
    run_name: str | None = None,
    material_state_path: Path | None = None,
) -> None:
    """Trace geometry-modified cells on a clean main-thread Sionna/Dr.Jit context."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path=config_path, run_name=run_name)
    mat_state = None
    scene_xml_override = None
    if material_state_path is not None:
        from src.materials.state import load_material_state

        mat_state = load_material_state(Path(material_state_path))
        rel_xml = mat_state.get("scene_xml_rel")
        if rel_xml:
            cand = cfg["paths"]["outputs_dir"] / rel_xml
            if cand.exists():
                scene_xml_override = cand
    ctx = load_simulation_context(cfg, scene_xml_override=scene_xml_override)
    cells_df = pd.read_parquet(cells_path)

    for earfcn, sub_df in cells_df.groupby("earfcn", sort=True):
        ch = int(earfcn)
        pg = trace_cells_for_earfcn(
            ctx,
            sub_df.reset_index(drop=True),
            ch,
            rt_overrides=rt_overrides,
            batch_size=batch_size,
            material_state=mat_state,
        )
        np.save(out_dir / f"pg_earfcn_{ch}.npy", pg.astype(np.float32))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective GPU re-trace worker for What-If GUI.")
    parser.add_argument("--cells", type=Path, required=True, help="Parquet file of modified cells.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write pg_earfcn_*.npy.")
    parser.add_argument("--batch-size", type=int, default=32, help="Max cells per solver call.")
    parser.add_argument("--rt-overrides", type=str, default=None, help="Optional JSON dict of RT overrides.")
    parser.add_argument("--config", type=Path, default=None, help="Optional config YAML path.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional named run identifier.")
    parser.add_argument("--material-state", type=Path, default=None, help="Optional material state.json path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    overrides = json.loads(args.rt_overrides) if args.rt_overrides else None
    run_retrace_worker(
        cells_path=args.cells,
        out_dir=args.out_dir,
        batch_size=int(args.batch_size),
        rt_overrides=overrides,
        config_path=args.config,
        run_name=args.run_name,
        material_state_path=args.material_state,
    )
