"""Build the Colab upload from local Vienna inputs without copying city-wide rasters."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from src.area_crop import crop_area_rasters
from src.config import load_config


ROOT = Path(__file__).resolve().parent


def find_input(expected: Path) -> Path:
    if expected.is_file():
        return expected
    # The upstream dataset uses estimated_cell_info and vienna_city_model.
    matches = [p for p in (ROOT / "data/raw").rglob(expected.name) if p.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Place a single uncompressed {expected.name} at {expected}")
    return matches[0]


def main():
    cfg = load_config(config_path=ROOT / "config/default.yaml", run_name="default")
    paths = cfg["paths"]
    for key in ("raw_bkm_tif", "raw_glm_tif"):
        paths[key] = find_input(paths[key])

    dest = ROOT / "outputs/colab"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        crop = Path(tmp) / "processed"
        paths["processed_dir"] = crop
        crop_area_rasters(cfg)
        archive = Path(tmp) / "Telecom-Digital-Twin.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for pattern in ("src/**/*.py", "web/*.js", "web/*.css", "web/*.html",
                            "config/default.yaml", "requirements.txt", "setup.sh", "run.sh"):
                for path in sorted(ROOT.glob(pattern)):
                    bundle.writestr(path.relative_to(ROOT).as_posix(), path.read_bytes().replace(b"\r\n", b"\n"))
            # Include the small curated reports, never a local run or simulation cache.
            for path in sorted((ROOT / "results").rglob("*")):
                if path.is_file() and "runs" not in path.relative_to(ROOT).parts:
                    bundle.write(path, path.relative_to(ROOT))
            for key in ("raw_cell_info_xlsx", "raw_scanner_parquet", "raw_phone_parquet"):
                bundle.write(find_input(paths[key]), paths[key].relative_to(ROOT))
            for path in crop.iterdir():
                bundle.write(path, f"data/processed/{path.name}")
            for path in (ROOT / "data/raw").rglob("*"):
                if path.name in {"LICENSE", "README.md"} and path.is_file():
                    bundle.write(path, path.relative_to(ROOT))
        output = archive.replace(dest / archive.name)
        print(f"Upload {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
