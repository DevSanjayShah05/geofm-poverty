# GeoFM-Poverty Dataset Card

## Dataset Summary

A large-scale dataset of multi-spectral satellite imagery paired with administrative-level poverty labels, designed for training and evaluating geospatial foundation models for socioeconomic inference.

**Size:** ~2M tiles across 50 countries (2018–2023)
**Imagery:** Sentinel-2 L2A (10 bands, 10m resolution) + VIIRS nighttime lights
**Labels:** World Bank poverty headcount ratio at $2.15/day per admin-2 region

---

## Languages

English (metadata and documentation)

## Dataset Structure

```
KEN.h5
├── tiles           (N, 10, 256, 256)  float32  normalized to [0,1]
├── timestamps      (N,)               int64    unix epoch seconds
├── admin2_id       (N,)               int32    GADM admin-2 region ID
├── lat             (N,)               float32  tile center latitude
├── lon             (N,)               float32  tile center longitude
└── change_score    (N,)               float32  NDVI/NDBI change magnitude
```

## Spectral Bands

| Index | Band | Wavelength | Resolution |
|-------|------|-----------|------------|
| 0     | B2   | 490nm (Blue)        | 10m |
| 1     | B3   | 560nm (Green)       | 10m |
| 2     | B4   | 665nm (Red)         | 10m |
| 3     | B5   | 705nm (Red Edge 1)  | 20m→10m |
| 4     | B6   | 740nm (Red Edge 2)  | 20m→10m |
| 5     | B7   | 783nm (Red Edge 3)  | 20m→10m |
| 6     | B8   | 842nm (NIR)         | 10m |
| 7     | B8A  | 865nm (NIR narrow)  | 20m→10m |
| 8     | B11  | 1610nm (SWIR 1)     | 20m→10m |
| 9     | VIIRS| Nighttime lights    | 500m→10m |

## Label Sources

- **World Bank Poverty API** (`SI.POV.DDAY`): Poverty headcount ratio at $2.15/day (2017 PPP)
- **DHS Wealth Index**: Demographic and Health Survey asset-based wealth index
- **Spatial join**: Labels joined to GADM 4.1 admin-2 boundaries

## Countries

50 countries across Sub-Saharan Africa (22), South/Southeast Asia (15), and Latin America (13).

See `configs/data.yaml` for the full country list with ISO3 codes.

## Splits

| Split | Countries | Tiles | Usage |
|-------|-----------|-------|-------|
| pretrain | 50 | ~2M | Foundation model pretraining |
| finetune_train | 30 | ~1.2M | Supervised fine-tuning |
| finetune_val | 10 | ~400K | Validation |
| zeroshot | 20 | ~800K | Zero-shot evaluation (no labels seen during training) |

## Preprocessing

1. Annual median composite (January–December), cloud-masked via SCL band
2. Percentile normalization: clip to [2nd, 98th] percentile per band
3. Tiled to 256×256 pixels at 10m (= 2.56km × 2.56km per tile)
4. VIIRS log-scaled: `log1p(avg_rad) / 10`

## Known Limitations

- Cloud cover: some tiles in tropical regions have residual cloud artifacts
- Label resolution mismatch: poverty labels are at admin-2 (~district) level; tile-level poverty may vary significantly within a district
- Temporal gap: survey labels may not align perfectly with imagery year
- Coverage: excludes North Africa, Middle East, and most of East Asia

## Citation

```bibtex
@inproceedings{geofmpoverty2025,
  title     = {GeoFM-Poverty: A Geospatial Foundation Model for Poverty Nowcasting in Data-Scarce Regions},
  author    = {YOUR NAME},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

## License

CC-BY-4.0. Satellite imagery sourced from Copernicus/ESA (open access) and NOAA VIIRS (public domain). Poverty labels from World Bank Open Data (CC-BY-4.0).
