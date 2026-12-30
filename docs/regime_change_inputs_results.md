# Regime-change inputs: what the prompts showed, and how the flag scored

Read on 30 December 2026 from the public release database of 17 December 2026 (8 production scans, July to December 2026; ACLED through November). No experiment was scored to a verdict here. This is the evidence for repairing the inputs (`horizon_scanner/rc_inputs.py`, `PYTHIA_HS_RC_INPUTS_V2`), and the baseline a later comparison starts from.

## What the December prompts showed

| Country | "Political violence events" shown, 12 months | Violent events in ACLED |
| --- | --- | --- |
| Ukraine | 286 | 92,143 |
| Russia | 10 | 22,237 |
| Myanmar | 768 | 9,751 |
| Sudan | 348 | 3,220 |

- The median of the 45 countries with at least 100 violent events was shown 24% of them.
- Drought: 71 of 92 prompts showed only zeros, and 49 repeated a month. Floods: 36 and 64 of 105. Cyclones: 29 of 38 showed only zeros.
- Past GDACS alerts were mentioned in 2 of 105 flood prompts and in no drought or cyclone prompt.

## How the flag scored on the approved events

Five episodes fell in scanned countries, below the ten needed for a result. Level 1 or above came before four of them; level 2 or above before two, and for one of those (Yemen) only after deaths had already risen. Of the level 2 flags whose windows had closed, none was followed by its event: 0 of 10 for conflict escalation, 0 of 4 for displacement, 0 of 4 for cyclone alerts, 0 of 1 for flood alerts.

## What is not known

Whether the repaired inputs improve the flag. The change reaches every country at once, so there is no comparison group inside a scan: a before-and-after reading mixes the repair with the month. Flood and cyclone impact was not scored, because `haz_resolutions` is not in the public release.
