# The Vienna 4G/5G Drive-Test Dataset: An Open Resource for Mobile Network Research

This repository provides the **Vienna~4G/5G Drive-Test Dataset**, a large-scale collection of cellular measurements recorded across Vienna, Austria. The dataset combines passive scanner measurements with active handset logs, enabling joint analysis of network-side and user-side observations. All measurements are georeferenced and span diverse urban and suburban environments.

The dataset is intended to support reproducible research in radio propagation analysis, coverage modeling, base station localization, and data-driven methods for next-generation mobile networks.

---

## 📁 Repository Structure

- `estimated_cell_info/` – Inferred deployment descriptors (cell locations, sectors, antenna heights)
- `phone` – Drive-test measurement data handset
- `scanner/` – Drive-test measurement data scanner
- `vienna_city_model/` – Building and terrain model of Vienna

---

## 📄 Licensing

- **Measurement data and inferred deployment descriptors** are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Documentation (this README and related docs)** is licensed under **CC BY 4.0**.
- **Building and terrain data** are provided under their original license by the City of Vienna; see the README in `city_model/` for details and required attribution.

---

## 📖 Citation

If you use this dataset, please cite the dataset and the associated journal paper:

> Vienna~4G/5G Drive-Test Dataset, Zenodo, DOI: https://doi.org/10.5281/zenodo.18322065
> and the associated publication describing the dataset.

