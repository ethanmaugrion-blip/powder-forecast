# Powder Forecast

Ranks six Colorado ski areas (Arapahoe Basin, Breckenridge, Copper, Eldora, Loveland, Winter Park) by how much new snow they should get by 8 AM.

- **Website:** `docs/index.html` (GitHub Pages). It shows the latest live forecast, plus replays of every night from 2021 to 2026.
- **Model:** v6.2, gradient-boosted trees that correct the HRRR, GFS and NBM weather models at 16 SNOTEL stations. Graded on gauge-confirmed big nights, it scored CSI 0.440, against 0.406 for HRRR alone.
- **Automation:** `.github/workflows/forecast.yml` runs `forecast.py` every afternoon at about 2:10 PM Mountain to make tonight's forecast. At about 9:40 AM it fills in what actually fell from SNOTEL. Results are saved in `docs/data/live.json`.
- **Model files** are downloaded from a shared Google Drive folder when the workflow runs.

To run it now: Actions tab, then "Nightly powder forecast", then "Run workflow".
