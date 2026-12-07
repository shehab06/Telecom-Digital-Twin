# 📱 UE-Based Drive-Test Measurements

This folder contains **smartphone-based drive-test logs** collected using Nemo Outdoor and commercial handsets. Measurements are recorded with a connected **user equipment (UE)** and include radio and mobility key performance indicators (KPIs).

---

## 🧭 Coordinate system

- **System:** WGS 84
- **EPSG:** 4326

---

## 📋 Measurement overview

### Long Term Evolution (LTE)

- **Mode:** connected UE
- **Key columns:**
  `measurement_id`, `time`, `latitude`, `longitude`,
  `rsrp`, `rsrq`, `rssi`, `sinr`,
 `dl_throughput`, `ul_throughput`,
  `operator`, `timing_advance`, `frequency`,
  `channel_number`, `pci`, `cell_id`, `enb_id`

- **Identifier semantics:**
  LTE cell metadata can be merged **directly via `cell_id`**.

---

### 5G New Radio (5G~NR) in non-standalone mode (NSA)

- **Mode:** connected UE, NSA
- **Columns:**
  `measurement_id`, `time`, `latitude`, `longitude`,
  `beam_index`, `beam_type`,	
  `rsrp`, `rsrq`, `rssi`, `sinr`, `pathloss`,
  `dl_throughput`, `ul_throughput`,
  `operator`, `timing_advance`, `frequency`,
  `channel_number`, `pci`,
  `cell_id_dummy`, `gnb_id_dummy`

#### Auxiliary identifiers (5G~NR only)

Unlike LTE, NSA-mode NR measurements do not expose physical NR cell IDs.

- `cell_id_dummy`: dataset-internal NR cell identifier
- `gnb_id_dummy`: dataset-internal gNB identifier (gNodeB)

These identifiers:
- are dataset-internal,
- are **only available for operator “A”**, and
- are `NULL` where no estimate is available.

Estimated cell metadata can be merged into the phone dataset via these identifiers.

---

## 📝 Notes

- All timestamps are stored as `datetime64[ns]` in **Coordinated Universal Time (UTC)**.
- Timing advance is reported in LTE or NR units depending on the radio access technology (RAT).
- Location data are raw **Global Navigation Satellite System (GNSS)** measurements.

---

## 📄 License

This folder contains dataset documentation and measurement data that are released under  
**Creative Commons Attribution 4.0 International (CC BY 4.0)**. See the repository root for the full licensing statement and citation instructions.
