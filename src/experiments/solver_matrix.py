"""Generate Phase 2 YAML inputs without starting a ray trace."""

import argparse
import csv
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CORE = {"A": (2_000_000, 5), "B": (2_000_000, 3),
        "C": (3_000_000, 5), "D": (3_000_000, 3)}


def factorial_profiles():
    """Yield stable IDs, experiment groups and RT settings, references first."""
    modes = [(True, True), (True, False), (False, False)]
    for los, specular, diffuse, refraction, (diffraction, edge) in product(
        (True, False), (True, False), (True, False), (False, True), modes
    ):
        if not any((los, specular, diffuse, refraction, diffraction)):
            continue
        flags = dict(los=los, specular_reflection=specular,
                     diffuse_reflection=diffuse, refraction=refraction,
                     diffraction=diffraction, edge_diffraction=edge)
        baseline = diffuse and not refraction and edge
        if los and specular:
            group = "reference" if baseline else "factorial"
        elif baseline and (los or specular):
            group = "diagnostic"
        else:
            group = "extended"
        suffix = "" if group == "reference" else "_" + "".join(
            str(int(flag)) for flag in flags.values()
        )
        for label, (samples, depth) in CORE.items():
            yield label + suffix, group, dict(samples_per_tx=samples, max_depth=depth, **flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include extended diagnostic combinations")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase2_configs")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Supply distinct nonnegative seeds.")
    base = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))
    rows = []
    for profile, group, settings in factorial_profiles():
        if group == "extended" and not args.full:
            continue
        for seed in args.seeds:
            name = f"rt_{profile}_s{seed}"
            rt = {**base["ray_tracing"], **settings, "seed": seed}
            rows.append(dict(run_name=name, group=group, **rt))
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        target = args.out / (row["run_name"] + ".yaml")
        cfg = {**base, "ray_tracing": {k: row[k] for k in base["ray_tracing"]}}
        target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with (args.out / "profiles.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} configurations to {args.out}")


if __name__ == "__main__":
    main()
