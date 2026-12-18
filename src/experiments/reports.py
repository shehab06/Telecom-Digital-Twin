"""Build reproducible experiment tables, charts and Markdown without tracing rays."""
from io import BytesIO
import json
from zipfile import ZipFile, Path as ZipPath

import pandas as pd

from src.config import ROOT_DIR, load_config, sanitize_run_name
from src.experiments import runs, splits

RESULTS = ROOT_DIR / "results"
CATEGORIES = {"validation": "01_validation", "calibration": "02_calibration",
              "solver": "03_solver", "materials": "04_materials"}
EPHEMERAL_STUDY_KEYS = frozenset({"minutes", "batch"})


def study_key(options):
    """Stable 12-char study directory hash invariant to per-invocation budget/batch flags."""
    canonical = {k: v for k, v in options.items() if k not in EPHEMERAL_STUDY_KEYS}
    return runs.sha256_json(canonical)[:12]
NOTES = {
    "validation": "Counts describe data availability. A blocked or underpowered partition needs review before use.",
    "calibration": "Fit rows only. Extra loss is hypothetical. MAE uses the fixed valid rows before the extra loss.",
    "solver": "Exploratory only. Compare matching splits, panels, ray budgets and seeds. "
              "MAE uses valid rows and can improve when support falls. No solver is approved here.",
    "materials": "Exploratory fit diagnostics. A small transmitter panel or one gradient probe cannot establish a material optimum.",
}


def audit_row(side, audit):
    counts = audit["counts_overall"]
    val = counts["val"]
    return dict(strategy=audit["strategy"], block_m=side, buffer_m=audit.get("buffer_m", 0),
                status=audit["status"], adequacy=audit.get("adequacy", "LOW CLUSTERS" if
                audit.get("cluster_warning") else ""), fit_rows=counts["fit"]["rows"],
                val_rows=val["rows"], val_tiles=val["tiles_10m"],
                groups=val.get("clusters", val.get("corridors")),
                holdout_rows=counts["outer_holdout"]["rows"],
                reason=", ".join(audit.get("blocked_reasons", []) + audit.get("underpowered_reasons", [])))


def audit_run(source, side):
    """Inspect the prepared runner's split before any fitting, using only CPU."""
    snapshot = ROOT_DIR / "outputs" / "runs" / sanitize_run_name(source) / "config_snapshot.yaml"
    cfg = load_config(snapshot, run_name=source, write_processed=True)
    scanner = pd.read_parquet(cfg["paths"]["scanner_parquet"])
    eligible = scanner.in_2km & scanner.in_sim_cells & (scanner.rsrp_dbm >= cfg["validation"]["min_measured_rsrp_dbm"])
    if cfg["validation"]["exclude_indoor_gnss"]:
        eligible &= ~scanner.is_indoor_gnss
    scanner = scanner.loc[eligible].reset_index(drop=True)
    spatial = splits.make_splits(scanner, cfg, inner_block_m=side)
    rows = [audit_row(side, splits.audit_spatial_splits(spatial, scanner, cfg=cfg))]
    for buffer in (50, 100):
        _, audit = splits.make_road_segment_splits(scanner, cfg, mode="mode_2a",
                                                  spatial_split_df=spatial, buffer_m=buffer)
        rows.append(audit_row(side, audit))
    metadata = dict(source=source, stage="validation", side=side, split=splits.compute_split_hash(spatial),
                    config=runs.sha256_file(snapshot))
    folder = RESULTS / CATEGORIES["validation"] / "runs" / source / runs.sha256_json(metadata)[:16]
    publish(folder, "validation", {"results": pd.DataFrame(rows)}, metadata, snapshot,
            "Eligible scanner observations only. The solver splits before filtering, so verify split hashes before comparing.")


def solver_tables(frame):
    """Keep validation, full fit and reduced-panel screening in separate CSVs."""
    ok = frame.loc[frame.status == "OK"].copy()
    failed = frame.loc[frame.status != "OK"]
    tables = {}
    if not ok.empty:
        ok = ok.drop_duplicates(["trace", "subset", "profile"])
        ok = ok.sort_values(["tx", "samples_per_tx", "seed", "mae", "seconds", "profile"],
                            na_position="last")
        fit = ok.loc[ok.subset == "fit"]
        for name, part in (("validation", ok.loc[ok.subset == "val"].sort_values(["seed", "profile"])),
                           ("fit", fit.loc[fit.panel.eq(False)]),
                           ("screening", fit.loc[fit.panel.eq(True)])):
            if not part.empty:
                tables[name] = part.copy()
    if not failed.empty:
        tables["failures"] = failed
    if not tables:
        raise ValueError("No readable solver rows")
    first = next(iter(tables))
    return {"results": tables.pop(first), **tables}


def material_tables(frame=None, probe=None):
    tables = {}
    if frame is not None:
        frame = frame.copy()
        frame["setting"] = "Reference"
        for name in ("building", "ground"):
            column = name + "_scattering_coefficient"
            if column in frame:
                mask = frame[column].notna()
                frame.loc[mask, "setting"] = name.title() + " " + frame.loc[mask, column].astype(str)
        tables["results"] = frame
    if probe:
        rows, sweep = [], []
        for mode, item in probe["modes"].items():
            for raw in item.get("rows", []):
                row = dict(raw)
                large, small = row.pop("fd")
                rows.append(dict(mode=mode, cell=probe["cell"], earfcn=probe.get("earfcn"),
                                 **row, fd_large=large, fd_small=small))
            sweep.extend(item.get("sweep", []))
            if item.get("reason"):
                rows.append(dict(mode=mode, status="unavailable", reason=item["reason"]))
        if rows:
            tables["gradients" if tables else "results"] = pd.DataFrame(rows)
        if sweep:
            tables["slab" if tables else "results"] = pd.DataFrame(sweep)
    return tables


def chart(frame, title):
    """Use the first table only. Avoid averaging over unlike budgets or subsets."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 4.2), layout="constrained", dpi=150)
    ax = fig.subplots()
    ax.set_title(title, loc="left", weight="bold", pad=15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3ebef")
    blue = "#136c8b"
    if "mae_db" in frame:
        ax.barh(frame.strategy, frame.mae_db, color=blue)
        ax.set_xlabel("Validation MAE (dB)")
    elif "paired_delta_db" in frame:
        paired = frame.dropna(subset=["paired_delta_db"])
        ax.barh(paired.strategy, paired.paired_delta_db, color=blue)
        ax.axvline(0, color="#333333", linewidth=.7)
        ax.set_xlabel("Calibrated minus raw MAE on shared rows (dB)")
    elif "val_tiles" in frame:
        labels = [f"{r.block_m} m\n" + (f"+{r.buffer_m:g} m" if r.buffer_m else "spatial")
                  for r in frame.itertuples()]
        bars = ax.bar(range(len(frame)), frame.val_tiles, color=blue)
        ax.set_xticks(range(len(frame)), labels)
        ax.bar_label(bars, padding=3)
        ax.set_ylabel("Validation tiles")
        ax.margins(y=.18)
    elif "extra_loss_db" in frame:
        for ch, group in frame.groupby("earfcn"):
            ax.plot(group.extra_loss_db, group.mae, marker="o", label=str(ch))
        ax.legend(title="EARFCN")
        ax.set(xlabel="Hypothetical extra loss (dB)", ylabel="Fit MAE (dB)")
    elif "setting" in frame and "support" in frame:
        ax.barh(frame.setting, frame.support, color=blue)
        ax.set_xlabel("Mean support (%)")
    elif "mae" in frame and frame.subset.eq("val").all():
        fig.clear()
        axes = fig.subplots(1, 2)
        if "decision" in frame and "Rejected" in frame.decision.values:
            title += " · Candidate rejected"
        fig.suptitle(title, weight="bold", ha="left", x=.04)
        for axis, metric, unit in zip(axes, ("mae", "support"), ("Mean MAE (dB)", "Mean support (%)")):
            for (name, rays), group in frame.groupby(["profile", "samples_per_tx"]):
                axis.plot(group.seed.astype(str), group[metric], "o", markersize=7,
                          label=f"{name} · {rays/1e6:g}M")
            axis.set(xlabel="Seed", ylabel=unit)
            axis.grid(axis="y", color="#e3ebef")
            axis.margins(x=.25, y=.25)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="best", frameon=True)
    elif "mae" in frame and "support" in frame:
        pts = ax.scatter(frame.support, frame.mae, c=frame.samples_per_tx / 1e6, cmap="viridis", s=55)
        fig.colorbar(pts, ax=ax, label="Rays per TX (millions)")
        if len(frame) <= 4:
            for r in frame.itertuples():
                ax.annotate(f"{r.profile} / {r.seed}", (r.support, r.mae),
                            xytext=(4, 5), textcoords="offset points", fontsize=8)
            ax.margins(x=.32, y=.2)
        ax.set(xlabel="Mean support (%)", ylabel="Mean MAE (dB)")
    elif "full_loss" in frame:
        ax.plot(frame.thickness_m, frame.full_loss, marker="o", color=blue)
        ax.set(xlabel="Ground thickness (m)", ylabel="Full loss")
    else:
        counts = frame.status.value_counts()
        ax.barh(counts.index, counts, color=blue)
        ax.set_xlabel("Records")
    buf = BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def preview(frame):
    columns = ["strategy", "mae_db", "raw_mae_db", "calibrated_mae_db", "common_valid", "paired_delta_db",
               "block_m", "buffer_m", "val_rows", "val_tiles", "adequacy",
               "setting", "profile", "seed", "samples_per_tx", "max_depth", "earfcn",
               "extra_loss_db", "mode", "parameter", "stage", "mae", "rmse", "bias",
               "support", "seconds", "status", "decision"]
    keys = [key for key in columns if key in frame and frame[key].notna().any()]
    if not keys:
        return []
    labels = {"block_m": "Block (m)", "buffer_m": "Buffer (m)", "val_tiles": "Validation tiles",
              "mae_db": "MAE (dB)", "raw_mae_db": "Raw MAE (dB)", "calibrated_mae_db": "Calibrated MAE (dB)",
              "paired_delta_db": "Paired change (dB)", "status": "Execution" if "profile" in frame else "Status",
              "samples_per_tx": "Rays", "max_depth": "Depth", "earfcn": "EARFCN",
              "mae": "MAE (dB)", "rmse": "RMSE (dB)", "support": "Support (%)",
              "bias": "Bias (dB)", "extra_loss_db": "Extra loss (dB)"}
    header = [labels.get(k, k.replace("_", " ").title()) for k in keys]
    rows = ["| " + " | ".join(header) + " |", "|" + "---|" * len(keys)]
    for values in frame[keys].head(20).itertuples(index=False, name=None):
        cells = ["—" if pd.isna(v) or v == "" else f"{v:,.2f}" if isinstance(v, float) else str(v)
                 for v in values]
        rows.append("| " + " | ".join(cells) + " |")
    if len(frame) > 20:
        rows.extend(["", "Showing the first 20 rows. The CSV includes all rows."])
    return rows


def publish(folder, category, tables, metadata, snapshot, context=""):
    frame = tables["results"]
    if frame.empty:
        raise ValueError("No experiment results to publish")
    source = metadata["source"]
    title = f"{category.title()} · {source}"
    if "subset" in frame and "mae" in frame:
        subset = frame.subset.iloc[0]
        label = "Validation" if subset == "val" else "Fit"
        title += f" · {label}"
    if "status" in frame and frame.status.eq("FAILED").all():
        title += " · Failed"
    if "paired_delta_db" in frame:
        note = "Validation rows only. Negative paired changes indicate an improvement on shared valid rows."
    else:
        note = NOTES[category]
    files = []
    for name, table in tables.items():
        runs.atomic_write_text(folder / f"{name}.csv", table.to_csv(index=False, lineterminator="\n"))
        files.append(f"| [{name.replace('_', ' ').title()}]({name}.csv) | {len(table)} |")
    runs.atomic_write_bytes(folder / "configs/source.yaml", snapshot.read_bytes())
    runs.atomic_write_json(folder / "configs/settings.json",
                           {**metadata, "tables": list(tables), "title": title, "context": context, "note": note})
    runs.atomic_write_bytes(folder / "plots/overview.png", chart(frame, title))
    lines = [f"# {title}", "", context, "", note, "", *preview(frame), "", "## Tables", "",
             "| Download | Rows |", "|---|---:|", *files, "",
             "![Overview](plots/overview.png)", "",
             "[Source configuration](configs/source.yaml) · [Study settings](configs/settings.json)", ""]
    runs.atomic_write_text(folder / "report.md", "\n".join(lines))
    print("Report", folder / "report.md", flush=True)


def publish_run(out, options):
    """Render a completed study from its saved ledger, including failed attempts."""
    category = options["stage"]
    source = sanitize_run_name(options["source"])
    study = study_key(options)
    settings = {**options, "input": out.name, **json.loads((out / "fit.json").read_text())}
    folder = RESULTS / CATEGORIES[category] / "runs" / source / f"{out.name}-{study}"
    if category == "calibration":
        tables = {"results": pd.read_csv(out / "bias_fit.csv").sort_values(["earfcn", "extra_loss_db"]),
                  "offsets": pd.read_csv(out / "offsets.csv")}
    elif options["gradient"]:
        probe = json.loads((out / "gradient_report.json").read_text())
        tables = material_tables(probe=probe)
        settings["probe"] = {key: value for key, value in probe.items() if key != "modes"}
    else:
        ledger = pd.read_csv(out / study / "solver_matrix.csv", dtype={"trace": str})
        tables = solver_tables(ledger) if category == "solver" else material_tables(ledger)
        carriers = []
        source_rows = pd.concat(tables.values(), ignore_index=True)
        for row in source_rows.loc[source_rows.status == "OK"].itertuples():
            band = pd.read_csv(out / "traces" / row.trace / f"{row.subset}.csv")
            if category == "materials":
                band["setting"] = row.setting
            carriers.append(band.assign(profile=row.profile, seed=row.seed, subset=row.subset,
                                        trace=row.trace, tx=row.tx, samples_per_tx=row.samples_per_tx))
        if carriers:
            tables["per_carrier"] = pd.concat(carriers, ignore_index=True)
    context = f"Study `{study}` · {options['side']} m inner blocks · {len(tables['results'])} primary rows."
    if "failures" in tables:
        context += f" See failures.csv for {len(tables['failures'])} failed attempts."
    if options["gradient"]:
        context += " Single-transmitter gradient check and ground thickness sweep."
    if category == "solver":
        context += " A successful execution does not grant scientific approval."
    publish(folder, category, tables, settings, out / "config_snapshot.yaml", context)


def publish_comparison(profile, frame, bands=None):
    category = "validation" if bands is None else "calibration"
    source = "split_comparison"
    tables = {"results": frame}
    if bands is not None:
        tables["per_carrier"] = bands
    metadata = dict(source=source, stage=category, config=runs.sha256_file(profile),
                    tables_sha256={k: runs.sha256_json(df.to_csv(index=False)) for k, df in tables.items()})
    folder = RESULTS / CATEGORIES[category] / "runs" / source / runs.sha256_json(metadata)[:16]
    publish(folder, category, tables, metadata, profile,
            "Historical diagnostic configuration. The independent region has no shared transmitters to calibrate.")


def rebuild_archive(root=RESULTS):
    """Only read the curated evidence, so a new checkout reproduces the reports."""
    with ZipFile(root / "archive/evidence.zip") as archive:
        base = ZipPath(archive)

        def read(name):
            return json.loads((base / name).read_bytes())

        def csv(name):
            return pd.read_csv(BytesIO((base / name).read_bytes()))

        rows = [audit_row(side, read(f"validation/check_{side}m/{file}.json"))
                for side in (100, 150, 200) for file in ("split_counts", "road_50", "road_100")]
        region = read("validation/region_support.json")
        publish(root / CATEGORIES["validation"], "validation", {"results": pd.DataFrame(rows)},
                dict(source="Phase 1 audit", region=region), root / "archive/validation.yaml",
                f"The 150 m split has {rows[3]['groups']} validation clusters. With a 50 m road buffer, "
                f"{rows[4]['val_tiles']} validation tiles remain. The independent region has "
                f"{region['eligible']:,} eligible observations. No new split was approved.")

        snapshot = base / "config_snapshot.yaml"
        meta = dict(source="testnew", revision="96af216", **read("fit.json"))
        publish(root / CATEGORIES["calibration"], "calibration",
                {"results": csv("bias_fit.csv").sort_values(["earfcn", "extra_loss_db"]),
                 "offsets": csv("offsets.csv")}, meta, snapshot,
                "The 8.88 dB figure applies only to EARFCN 6250 with 4 dB extra loss on fit rows.")
        studies = {read(f"{p.name}/settings.json")["stage"]: p.name for p in base.iterdir()
                   if p.is_dir() and (p / "settings.json").is_file()}
        matrix = csv(studies["matrix"] + "/solver_matrix.csv")
        pilot = csv(studies["pilot"] + "/solver_matrix.csv")
        tables = solver_tables(pd.concat([matrix, pilot], ignore_index=True))
        tables["results"]["decision"] = tables["results"].profile.map(
            {"A": "Reference", "C_111100": "Rejected"})
        carriers = csv("carriers.csv")
        for category, group, data, context in (
            ("solver", "matrix", tables,
             "**Reference A retained. C_111100 failed review.** The refit used refraction and the "
             "original support check used the wrong unit. The table shows historical raw-row scores. "
             "The pilot repeats two screening rows and is counted once."),
            ("materials", "sensitivity", material_tables(csv(studies["sensitivity"] + "/solver_matrix.csv"),
                                                        read("gradient_report.json")),
             "The scattering sweep used eight transmitters. The gradient check used cell 306709 on "
             "EARFCN 1871. No full-loss derivative passed with diffraction enabled."),
        ):
            ids = pd.concat([df for df in data.values() if "trace" in df])
            columns = ["trace", "subset", "profile", "seed", "tx", "samples_per_tx"]
            if "setting" in ids:
                columns.append("setting")
            data["per_carrier"] = ids[columns].merge(carriers, on=["trace", "subset"], validate="one_to_many")
            settings = read(studies[group] + "/settings.json")
            if category == "materials":
                settings["probe"] = read("probe_input.json")
            publish(root / CATEGORIES[category], category, data, {**meta, **settings}, snapshot, context)


if __name__ == "__main__":
    rebuild_archive()
