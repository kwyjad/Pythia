## Fred in brief

Fred is an experimental, automated system that forecasts humanitarian impact. Monthly it looks at about 120 countries and asks how many people floods and tropical cyclones will affect, how many people armed conflict will kill and newly displace, how many people will be in food crisis, and whether a major flood, drought or cyclone alert will be raised. Each forecast covers six months and is a probability distribution, not a single number. Fred later grades its forecasts and uses the grades to adjust how it forecasts. No person reviews its output; do not use it for decisions. Its code is called Pythia.

### The monthly cycle

1. **The 11th: refresh and grade.** Fred refreshes the data it grades against, settles past forecasts, scores them, refits its model weights and corrections, and publishes (Sections 2, 7 and 8).
2. **The 13th: forecast.** Fred scans every country and hazard for unusual risk, chooses its questions and sends them to its models through the providers' cheaper batch service; forecasts usually finish by the 17th (Sections 3 to 5).
3. **Then:** Sibyl, an independent research agent, reforecasts 15 questions from the open web; Fred writes a plain-language report; everything is published (Sections 6, 9 and 10).
4. **Every Sunday:** fast-moving feeds are refreshed (conflict forecasts, disaster alerts, humanitarian reports, political events, news indicators).
5. **Days 1 to 12:** a daily check fetches the newest CrisisWatch bulletin.

### What gets forecast and how it is graded

| Question | What is asked | Where | What grades it |
| --- | --- | --- | --- |
| Conflict deaths | Deaths from armed conflict each month | Every country where conflict goes forward | ACLED deaths across all event types |
| Conflict displacement | People newly displaced by conflict each month | Countries whose displacement is reported in most months | IDMC, then OCHA or UN figures, then the rise in IOM's displaced count as a floor |
| Flood and cyclone people affected | People affected each month | Countries where the hazard goes forward | Fred's resolution machine (storm tracks, disaster alerts, ReliefWeb, IFRC, IDMC) |
| Drought food crisis | People in IPC Phase 3 or worse | Countries with a FEWS NET or IPC figure in the last nine months | FEWS NET, else the IPC |
| Yes/no disaster events | Will an orange or red flood, drought or cyclone alert be raised? | Every flood, drought and cyclone hazard that goes forward | GDACS alerts |

Details in Sections 4 and 7.

### How a forecast is made

1. **Evidence.** Fred gathers web sources on change and on the current situation (Section 3).
2. **Regime change.** A model judges whether the coming months may break from the historical pattern, and how likely and large a break would be.
3. **Triage.** A model scores how serious the hazard is; flagged hazards skip this. From the February 2027 run, large standing crises are also asked about by fixed rules on recorded figures (Section 3).
4. **Counter-evidence.** For flagged floods, droughts and cyclones, Fred searches for reasons the change might not happen; for conflict it does not.
5. **Two tracks.** Flagged questions go to a four-model ensemble (Claude Opus 5.5, GPT-6.1 Sol, Gemini 4 Argon, Gemini 3.8 Flash); serious unflagged questions go to Gemini 3.8 Flash alone. From the 13 January 2027 run, conflict-death questions go to the ensemble where the country's record is least sure instead of where flagged (Section 5).
6. **Combining.** The models' answers are averaged into one forecast, and that average is the published forecast. Calibration weights tilt it toward the models with the better record once a hazard and measure has twenty scored questions; below that every model counts equally. A correction for each model's known lean is worked out and scored beside the forecast, but not used. For conflict deaths the published figure starts from the country's own record of monthly deaths and blends in the models' view by a weight fitted on past questions, and never less than a quarter (Section 5).
7. **Second reader.** Sibyl publishes its own forecasts for 15 questions beside the ensemble's (Section 6).

### Experiments running now

| Experiment | What is compared | Split | Results due |
| --- | --- | --- | --- |
| Calibration advice | Past-performance advice shown against none | Half the questions | Ten scored questions per half |
| Regime-change wording | "Move the forecast" against "widen it" | Half of ensemble questions, conflict deaths apart | Ten scored questions per half |
| Counter-evidence | Shown against not shown | Half of eligible flood, drought and cyclone questions, from December 2026 | Forty resolved questions per half |
| Regime-change second reader | GPT-6.1 Sol's unused judgements against Gemini 3.8 Flash's | Every assessment | Owner decision after two months |
| New model versions | A new model starts from its predecessor's record | All questions | Twenty scored questions per hazard and measure |
| Sibyl advice | Trials shown their own track record against not | Half of Sibyl's questions | Ten scored questions per half |
| Sibyl data pack | A trial with Fred's structured data against one without | Within every Sibyl question | Ten scored questions |
| Sibyl second model | Sibyl's pool with an extra GPT-6.1 Sol trial, unpublished | Every researched question | Twenty resolved questions |
| Sibyl prior weight | Weight on Sibyl's mechanical prior | All resolved Sibyl questions | Twenty resolved questions |
| Sibyl critic | Sibyl's forecast after a debate with a GPT-6.1 Sol critic, unpublished, against the forecast it published | Every researched question, January to June 2027 | Twenty resolved questions |
| Published conflict forecast | The anchored forecast, published from December 2026, against the ensemble forecast it replaced, on each track | Every conflict-death question | Watched from forty paired questions; reverted if clearly worse |
| Conflict-death references | New references and a correction of each model around its start, against the reference pool; unpublished | Every conflict-death question | Forty to sixty questions each |
| Rewritten conflict prompt | The prompt the ensemble now gets on conflict deaths, against the prompt it replaced, both asked of Claude Opus 5.5 | Every conflict-death question sent to the ensemble, from January 2027; the old prompt's answer is unpublished | Sixty paired questions, or forty if clear; if the new prompt is clearly worse, a return to the old one is proposed |
| Uncertainty routing | Conflict-death questions sent to the ensemble where the country's record is least sure, against where the flag would have sent them | Every conflict-death question, from January 2027 | Thirty resolved questions per track |
| Five further conflict prompts | Each changes one thing in the rewritten prompt | Those past and live results keep, within a spending cap; unpublished | Sixty paired questions each, or forty if clear |
| Minimum model share | The published blends, where the models carry at least a quarter, against the same blends on the weight the models earned; the difference is what the minimum costs | Every conflict-death question and every food-crisis question on the ensemble track, from January 2027 | Sixty paired questions; reported, never reversed by itself |
| Statistical drought, cyclone and food-crisis forecasts | A fitted reference for each, pooled with the models as an anchored forecast, against the published forecast | Every drought and cyclone event question and every food-crisis question; unpublished, except food crisis on the ensemble track from the 13 January 2027 run | Forty paired questions, or a decision rule each scoring round |
| Escalation screen and judge | A statistical chance of conflict onset or major escalation for every country, and two models' reading of the twelve highest, against the reference distribution alone; unpublished | Every country, every month | Sixty scored countries; the models' reading sixty scored country-months |

One register records every experiment and how and when it will be judged; each scoring round reports where each stands and flags overdue decisions.

### What Fred cannot see yet

- **Ground truth for people affected is thin.** Many floods and storms are never reported with a figure; those months stay ungraded.
- **EM-DAT is not read.** The disaster database at the top of Fred's impact ladder needs an account Fred does not have.
- **Few questions have resolved.** Most measures have well under a hundred scored questions, so skill figures carry wide margins.
- **Sibyl's record is short.** 47 scored questions by November 2026, no clear difference from the ensemble.
- **Some displacement forecasts cannot be marked.** Older forecasts for rarely reported countries are kept out of learning and skill.

### Where to look on the dashboard

The top bar holds five pages. Every page says the forecasts are experimental.

- **This month's forecast** (the home page): the forecasts that need attention, each with its decision point, and a link to the full report and its PDF.
- **Countries** and **All forecasts**: every country and question, with evidence and transcripts.
- **Track record**: scores, benchmarks and the written analysis reports.
- **How it works**: how Fred works in plain words, the slide decks, and the system pages beneath it: **Latest run** (the latest run, impact map and risk table, and the test-data switch), **Scan and break check** (scan scores and regime-change flags), **Data sources** (the data behind the forecasts, by source), **Deep research** (Sibyl's forecasts beside the ensemble's), **Experiments** (every test Fred is running on itself and when it is judged), **Costs** and **Downloads**, with this document and the AI prompts for researchers.

## 1. Purpose and key terms

Fred converts noisy, scattered observations into probability statements about the near future. It assumes that base rates matter: for most humanitarian measures the best starting point is what usually happens in a country in that season. It also assumes base rates are not enough. Conflicts escalate, policies change and seasons fail, and a central aim is to notice when "business as usual" may not hold and to move probability accordingly.

Fred is also built to be checked. Every stage writes its inputs, its model calls and its outputs into one database, which is kept for each run. Any forecast can be traced back to the evidence and the instructions behind it.

Its sources are imperfect proxies for humanitarian impact. They reflect who reports, where access allows, and how each organisation defines its figures. Fred does not hide this. It states uncertainty through the width of its forecasts, through the notes it attaches to thin or stale data, and through the regime-change flags, and it leaves a month ungraded rather than guess its outcome.

Forecasts are distributions because a decision about a humanitarian response turns on the tail as much as the middle: a 10% chance of half a million people affected calls for different preparation than a certain 20,000. Each forecast is stored both as numbers and with readable band labels.

### Key terms

A **hazard** is a class of risk Fred tracks the same way in every country. Four are active: armed conflict (ACE), drought (DR), flood (FL) and tropical cyclone (TC). Several other codes exist but are switched off (Section 12).

A **question** is one country, hazard and measure, forecast for each of the next six months. Month 1 is the first month after the forecast is made.

A **forecast** is a probability distribution over a fixed set of size bands for each month, or a single probability for a yes/no question. The bands always start with a band for exactly zero.

A **fact** is a cleaned monthly figure taken from a source, recorded with where it came from and when.

A **resolution** is the graded outcome for one month of one question. Some months stay unresolved because no source can answer them (Section 7).

| Measure | Shown on the dashboard as | What it counts | Bands |
| --- | --- | --- | --- |
| People affected | `PA` | People affected by a flood or cyclone, or newly displaced by conflict | 0; 1 to 9,999; 10,000 to 49,999; 50,000 to 249,999; 250,000 to 499,999; 500,000 or more |
| Conflict deaths | `FATALITIES` | Deaths in armed conflict | 0; 1 to 4; 5 to 24; 25 to 99; 100 to 499; 500 to 999; 1,000 or more |
| Food crisis | `PHASE3PLUS_IN_NEED` | People in IPC Phase 3 (crisis) or worse | 0; 1 to 99,999; 100,000 to 999,999; 1 to 5 million; 5 to 15 million; 15 million or more |
| Event | `EVENT_OCCURRENCE` | Whether GDACS raises an orange or red alert | Yes or no |

## 2. Data: sources and how they are refreshed

Fred reads three kinds of data. **Ground-truth sources** give the figures questions are graded against. **Context feeds** describe the situation and the outlook and are shown to the models. **Web evidence** is gathered fresh by search for each country and hazard during the horizon scan (Section 3).

### Ground-truth sources

- **ACLED** (the Armed Conflict Location and Event Data project) counts conflict events and deaths. Fred stores one figure a month per country: deaths across all event types. A month is stored only once it has ended and ACLED's weekly releases have covered it. The part of the month in progress that ACLED already holds is kept apart, with the date it was read, and deaths are kept by day; neither is ever read as a month. An estimate of the month in progress built from them is used only by a scored reference forecast (Section 8).
- **IDMC** (the Internal Displacement Monitoring Centre) records displacement. Fred keeps only the figures IDMC marks as caused by conflict and recommends for totals, and sets aside any figure that spans more than a month.
- **ReliefWeb**, OCHA's humanitarian reporting site, is read by a small model for stated figures of people affected and people newly displaced by conflict. A figure is used only if its quote is found word for word in the report (Section 7).
- **IOM's Displacement Tracking Matrix (DTM)** counts people currently displaced. The rise between two close survey rounds gives a floor on new displacement.
- **IFRC GO**, the Red Cross and Red Crescent's operational database, gives people-affected figures from field reports and appeals.
- **GDACS** (the Global Disaster Alert and Coordination System) raises colour-coded alerts for floods, droughts and cyclones, and estimates how many people were exposed. Alerts grade the yes/no questions; exposure is used only as a ceiling.
- **The global storm-track archive** (IBTrACS) records every tropical cyclone's path and strength.
- **FEWS NET and the IPC** publish the number of people in Phase 3 or worse. FEWS NET covers about 48 countries; the IPC's own service covers others, and is read for a FEWS NET country once FEWS NET has stopped publishing for it. FEWS NET publishes a range, such as "1.0 to 2.49 million"; Fred stores both ends, and grades on the lower one.
- **Drought indicators**: crop-stress hotspots from the EU's Joint Research Centre (directly and through HDX Signals), the probability of a dry month from the seasonal outlook, and a three-month water-balance index (SPEI-3) computed from Copernicus data. These decide only whether a rise in food crisis can be called drought (Section 7).
- **EM-DAT**, the international disaster database, would sit at the top of the impact ladder, but Fred has no account and does not read it.

### Food-crisis figures

Food-crisis figures serve twice: as ground truth for food-crisis questions and as context in prompts. Fred reads FEWS NET first and the IPC's own service second. For each country and analysis it stores the current-situation figure, which grades questions, and the "most likely" projection, which is shown to the models as context only. Where both sources report the same month, FEWS NET is preferred. A country whose newest figure is more than nine months old is treated as no longer published, and no food-crisis question is asked for it. A separate read-only check is asking whether current Cadre Harmonisé figures for the Sahel can be found elsewhere.

### Context feeds

| Feed | What it gives | Regime change | Triage | Forecast | Sibyl pack |
| --- | --- | --- | --- | --- | --- |
| ReliefWeb reports | Recent situation reports (titles, sources, dates) | All | All | All | No |
| ACAPS INFORM Severity | Crisis severity, 0 to 10, with trend | All | All | All | Yes |
| ACAPS Risk Radar | Expected deteriorations and their triggers | All | All | All | Yes |
| ACAPS Daily Monitoring | Analyst-curated daily updates | All | All | All | Yes |
| ACAPS Humanitarian Access | How hard it is for aid to reach people | No | All | No | No |
| Food-crisis figures (FEWS NET, IPC) | Phase 3+ population, current and projected | ACE, DR | All | All; DR with projections | Yes |
| ACLED monthly summary | Recent conflict deaths and events | ACE | ACE | ACE (as the conflict base rate) | No |
| ACLED political events | Protests, riots and strategic developments | ACE | ACE | ACE | Yes |
| GDELT | News-coded conflict intensity over 7, 30 and 60 days | ACE | ACE | ACE | Yes |
| VIEWS, conflictforecast.org, ACLED CAST | Other systems' conflict forecasts | ACE | ACE | ACE | Only if the owner switches it on |
| ICG CrisisWatch | Monthly direction of each conflict and "On the Horizon" warnings | ACE | ACE | ACE | Yes |
| HDX Signals | OCHA's automated crisis alerts | All | All | All | Yes |
| NMME seasonal outlook | Temperature and rainfall outlook, chance of a dry or wet month | DR, FL, TC | DR, FL, TC | DR, FL, TC | Yes |
| ENSO state and forecast | El Niño or La Niña phase and outlook | DR, FL, TC | DR, FL, TC | DR, FL, TC | Yes |
| Seasonal cyclone outlooks | Expected basin activity | TC | TC | TC | Yes |
| GDACS alert history | Past alert months for the country | No | No | DR, FL, TC | Yes |
| Resolution machine base rates | How often and how badly the hazard has struck | No | No | FL, TC, DR people affected | No |

The rest of this section describes each feed in more detail.

### Humanitarian monitoring

**ReliefWeb.** Fred fetches up to 15 reports per country from the last 45 days, with title, source, disaster type and date.

**ACAPS** provides four products. INFORM Severity rates a crisis from 0 to 10, built from its impact, the conditions of the people affected and its complexity; Fred shows the latest score and how it compares with one and three months earlier. Risk Radar names crises expected to worsen and the events that would cause it. Daily Monitoring gives analysts' notes on recent developments. Humanitarian Access scores how far aid can reach people, and is shown only at triage.

**ACLED political events** add the detail behind the monthly counts: a protest movement growing, a coup, a ceasefire. Each event is attributed by the country ACLED itself records, never by the country Fred asked about.

**HDX Signals** is OCHA's automated monitor. It raises alerts when an indicator moves sharply. Each indicator is linked to hazards: conflict events and conflict displacement to armed conflict; disaster displacement to floods, cyclones and drought; food insecurity, crop stress and market prices to drought; crisis severity to all four. Fred filters alerts by country, hazard and the last 180 days, and notes that an indicator stays silent for six months after an alert, so silence is not proof of calm.

### Climate and seasonal outlooks

**The NMME seasonal outlook** (the North American Multi-Model Ensemble, from NOAA's Climate Prediction Center) gives temperature and rainfall anomalies for each country for the months ahead. For rainfall Fred shows the chance that the month falls in the driest third and in the wettest third of the model's record, beside the one in three an ordinary month carries. That chance means the same in a desert and a rainforest, which a rainfall shortfall in millimetres does not. Where the centre makes no forecast, as in a desert's dry season, Fred records no reading rather than "not dry". The outlook is issued around the 8th of each month.

**ENSO.** Fred works out the El Niño or La Niña phase itself, from the Oceanic Niño Index and NOAA's international definition: El Niño at +0.5 °C or above, La Niña at -0.5 °C or below, neutral between, with a strength band. It reads four numeric sources on every run and holds the index back to 1950. A phase is never stated without a number behind it, a sudden jump needs a second source to agree, and if no source can be read the last reading is carried forward with its age stated. The International Research Institute's ENSO page supplies the season-by-season outlook, the model plume and the Indian Ocean Dipole, but not the phase.

**Seasonal cyclone outlooks** come from several forecasters, each covering its own basins:

- **Tropical Storm Risk** publishes detailed outlooks for the Atlantic and the North-West Pacific: counts of named storms, hurricanes or typhoons and intense ones, the expected accumulated cyclone energy, comparisons with ten- and thirty-year norms, and the chances of an above-, near- or below-normal season.
- **NOAA** publishes ranges of storm counts and seasonal probabilities for the Atlantic (in May, updated in August) and the Eastern and Central Pacific.
- **Australia's Bureau of Meteorology** gives the chance of above-average activity for the Australian region and the South Pacific.
- **Météo-France La Réunion**, the regional centre for the South-West Indian Ocean, issues an outlook each October or November for the November to April season.
- The **North Indian Ocean** has no published count outlook, so its countries get a climatology block: average storm counts, the two seasonal peaks (April to June and October to December) and which coasts each part of the basin threatens, plus India's two-week cyclogenesis outlook when it is fresh.

Each outlook is stored once, with its issue date or a stated reason for having none. Each country is mapped to its basins; landlocked countries get nothing. The newest outlook from each source is shown first, older ones in a line each, with a warning when the outlooks are more than 120 days old.

### Conflict forecasts and assessments

**VIEWS** (Uppsala University and the Peace Research Institute Oslo) forecasts conflict deaths and the chance of at least 25 battle deaths, one to six months ahead, from historical patterns. It is strong on levels and trends and weak on sudden onset. **conflictforecast.org** gives news-based risk scores at three and twelve months and a violence-intensity outlook, which tend to catch escalation earlier. Where the two disagree, the models are asked to say why. **ACLED CAST** forecasts event counts by type: battles, explosions and remote violence, and violence against civilians. A shift between types can reveal a change in the character of violence that totals hide, and events are not deaths, which the prompt says. Only forecasts for months that have not yet passed are shown. Each states its age, and one older than two months is labelled as a historical prior rather than an outlook. ACLED CAST has served the same December 2025 vintage since January 2026, so its forecasts are out of date; where a source has nothing current, the prompt says so rather than leaving it out.

**ICG CrisisWatch** is the International Crisis Group's monthly bulletin. Fred records each country's direction (deteriorated, improved, unchanged) and the "On the Horizon" warnings. ICG's site blocks cloud servers, so Fred reads the Internet Archive's copy, asking for a fresh one each day from the 1st to the 12th. The prompt always names the newest edition held and says whether the country is listed in it, was last listed some months earlier, or is not covered by ICG at all; it warns when the edition is three or more months old. A heading that names several countries, such as "Israel/Palestine", is counted for each of them. Missing editions are recovered from the Internet Archive as far back as five years, a few each month and, until the five years are complete, a few more each week. The recovery waits between downloads, waits longer when the archive asks it to, and stops as soon as the archive refuses; the next attempt starts with the editions no earlier one reached.

**GDELT** codes world news into event records. Fred sorts conflict events into three tiers (direct violence, escalating posture, political deterioration), counts them per country and day, and tracks the cooperation-conflict balance and tone of reporting over 7, 30 and 60 days, with the direction of travel. The prompt says plainly that these are counts of reporting, not of deaths.

### How the data is refreshed

The main refresh runs on the 11th of each month, two days before the forecast. By then the month just ended is complete in ACLED, the CrisisWatch edition is out and the seasonal outlook has been issued. It runs in phases: the ground-truth connectors first (a failure there turns the run red but no longer stops the rest), then the resolution sources and the resolution machine for the last three months, then the context feeds, and finally a check of every table before the database is saved. A weekly refresh on Sundays updates the fast-moving feeds; it skips the 10th to the 13th, which belong to the monthly cycle. The drought water-balance index is rebuilt on the 8th, and the resolution machine's history is extended every night (Section 11).

Each feed is checked after every refresh. A table that should have been written and was not, a source that has gone quiet, and a vintage that has stopped moving are each reported by name. A source that could not be read is recorded as unread, never as empty: "the source said nothing happened" and "Fred could not reach the source" lead to different answers. A run that finds faults still finishes and saves its work, so one blocked source never costs the others their refresh, but it ends with a report of every fault, worst first, with what it cost and who owns it. Faults already diagnosed and being chased are registered with a review date, reported once rather than each time they recur, and reported again as overdue once that date passes.

Where several reports describe the same figure, Fred keeps the most recent report from the most authoritative source, and never a report with no value over one with a value. Every stored figure carries the date it was published and the date Fred read it; a publication date is never later than the day it was read.

## 3. Horizon scan: evidence, regime change, triage and counter-evidence

The horizon scan decides which questions to ask and how hard to work on each. It does not produce numbers. For each of the 120 listed countries it works through the four hazards one at a time, leaving out cyclones out of season.

### Web evidence

For each country and hazard, Fred gathers two packs of web sources by search. The search goes to Brave Search first, then OpenAI's web search if Brave finds nothing, then Google's. A pack keeps up to ten sources, and Fred stops searching once it is full.

- The **regime-change pack** looks for novelty: signs of escalation (triggers), signs of calm (dampeners), and signs that things continue as before (baseline). It covers the last 30 days for conflict and floods and 60 days for droughts and cyclones, and favours wire services and specialists.
- The **triage pack** looks at the current picture: the situation, the response, forecasts and vulnerability. It covers 60 days (90 for drought) and favours OCHA and humanitarian sources. It is told what the regime-change step found.

If the web search budget runs out and a hazard has no evidence at all, that hazard is not forecast.

Both packs are passed on to the forecasting models as "HS grounding evidence".

### Regime change

The regime-change step asks whether the process that generates outcomes may shift in the next six months: a conflict entering a new phase, a failed season, a policy change. A model (Gemini 3.8 Flash) gives three judgements: the **likelihood** of a shift, its **direction** (up, down, mixed or unclear) and its **magnitude**. The likelihood alone sets the level: below 0.15 is level 0, 0.15 or above level 1, 0.35 or above level 2, and 0.55 or above level 3.

Each hazard has its own prompt. All share a cautious default (likelihood and magnitude 0.05 unless the evidence says otherwise) and an expected spread: about 80% of assessments at or below 0.10 and about 3% at 0.55 or above. The conflict prompt lists six kinds of warning sign (military build-up, political triggers, social breakdown, economic shocks, outside intervention and broken peace processes). The drought prompt looks for consecutive failed seasons, an ENSO shift and rising food-crisis phases. The flood prompt weighs the season, rainfall outlooks and upstream conditions. The cyclone prompt forbids a likelihood above 0.03 outside the season.

The prompt carries the regime-change pack and the feeds marked in Section 2's table, with ICG's "On the Horizon" warnings given prominence because ICG flags few countries. A run-level check warns when too many assessments are elevated, for example more than 15% at level 2. Regime change is shown across the dashboard: as the highest level per country on maps and lists, as likelihood, direction, magnitude and score on triage tables, and as a summary panel with rationale and triggers on each question page.

A second model, GPT-6.1 Sol, receives the identical prompt as a **shadow**. Its answers are stored and never change a level, a track or a question. A monthly check on the 12th asks which of the two readers caught the real breaks (Section 8). Whether to use the second reader is the owner's decision after at least two months of results.

### Triage

Triage scores how serious the hazard is now, from 0 to 1, against anchors written for each hazard. For conflict the anchor is ACLED's deaths over the last twelve months: none, with no armed groups active, scores 0.02 to 0.10; 1 to 99 deaths 0.10 to 0.25; 100 to 499 deaths 0.25 to 0.45; 500 to 1,999 deaths 0.45 to 0.65; 2,000 to 9,999 deaths 0.65 to 0.85; and 10,000 or more 0.85 to 1.00. For drought, no food insecurity scores 0.02 to 0.10 and catastrophic drought with famine risk 0.85 to 1.00, with crisis-phase populations between. For cyclones, out of season with no active storm scores 0.02 to 0.05 and an intense storm on a direct track with landfall expected 0.75 to 0.95. The prompt also explains that triage and regime change are partly independent: a chronic crisis can score high on triage and low on regime change, and an emerging shift from a quiet base can do the reverse. It weighs, in order: current evidence, the regime-change result, the season, exposure and history, and vulnerability. A score of 0.50 or more makes the hazard **priority**; below that it is **quiet**.

Triage is skipped in three cases:
- the hazard is at regime-change level 1 or above, and goes straight to the full ensemble;
- a cyclone is out of season;
- a country has had no conflict deaths in the last two months and fewer than 25 in the last twelve, so conflict is left quiet without a model call.

Both the regime-change and triage steps run once per hazard, at temperature 0. A second pass with a different model can be switched on, but is off: two passes of the same model at temperature 0 give the same answer. The web searches for different hazards run in parallel; the model assessments run one at a time to control rate limits and cost. A hazard whose answer comes back malformed is repaired by a second model before it is given up.

From the February 2027 run, fixed rules read the recorded figures and ask about every scanned country in a **large standing crisis**, whatever triage says:
- **Food crisis:** a million or more people in Phase 3 or worse in the latest figures, where those are current enough to grade. The food question alone is asked, without the drought alert.
- **Conflict:** 500 or more deaths in the last twelve complete months, or 100 or more in any of the last three.
- **Floods and cyclones:** an orange or red GDACS alert in the same six calendar months in at least two of the last ten years.

A rule adds questions, for the single model, and never removes one. The prompt says which figure caused the question. A rule whose source is missing or out of date does nothing and says so. The limits were chosen after looking at the 2026 scans, so only later scans can test them.

Two changes follow from March 2027. Conflict is no longer triaged by a model, provided the rule has first run beside it for a month and the deaths data can be read; conflict questions then come from the regime-change flag and the rule. And floods and cyclones are scored on the chance of a serious event during the forecast window, rather than on what is under way today. That wording runs in February as a shadow, stored and unused, and takes over only if nearly all its answers can be read and it would not select more than half the countries.

Each month a scorecard lists the large outcomes that followed every scan, whether Fred had asked about them, what put them on the list, and what the rules alone would have caught.

### Counter-evidence

For each hazard at regime-change level 1 or above (at most two per country), Fred runs two or three searches for reasons the predicted change might not happen: for an expected conflict escalation, peace talks and ceasefire progress; for drought, revised rainfall forecasts. A model writes up the counter-evidence, past situations that looked similar but did not shift, stabilising factors, and a verdict: strong, moderate or weak counter-evidence, or inconclusive.

Fred does not run this check for conflict, from the December 2026 run: the regime-change flag that triggers it has not told a rise from a fall in conflict deaths, and the counter-evidence search looks only for reasons the flag is wrong. For the other hazards the check is stored for every eligible question. From the December 2026 run, half the eligible questions, chosen by a fixed rule on the question's name, are forecast without it, because the November 2026 performance review found that when models said this evidence moved them, it more often moved them away from the outcome. Once each half has 40 resolved questions, the scores decide whether it stays.

### What comes out

Each country and hazard ends with a triage score, a tier, the regime-change judgements and a **track**: Track 1 (the full ensemble) for level 1 or above, Track 2 (a single model) for priority hazards at level 0 and for questions a rule added, and no forecast otherwise. Level 2 or above always forces a forecast.

## 4. Questions

Each hazard that goes forward becomes one or more questions:

| Hazard | Questions |
| --- | --- |
| Armed conflict | Conflict deaths; conflict displacement where the country qualifies |
| Drought | Food crisis (IPC Phase 3+) where the figures are current; yes/no drought alert |
| Flood | People affected; yes/no flood alert |
| Tropical cyclone | People affected; yes/no cyclone alert |

**Conflict displacement** is asked only for countries whose conflict displacement is reported in most months: an IDMC figure, or a figure OCHA or the UN reported, in at least eight of the twelve months before the forecast window. A rise in IOM's count does not count toward the eight. If that record is missing or out of date, Fred reuses the previous run's list and says so. For the 2026 windows eight countries qualified (Haiti, Indonesia, Mali, Myanmar, Mozambique, Russia, Somalia and Ukraine). Where a conflict country has no displacement question, the dashboard and the monthly report say that displacement is not forecast for it, so the gap is never read as no risk.

**Food crisis** is asked only where FEWS NET or the IPC has published a current figure for the country no more than nine months before the first forecast month. Countries left out are named in the run log.

**People affected for drought** is not asked; drought is forecast as food crisis instead.

Questions are meant to be stable and comparable from month to month: the same measure and the same bands each time, so scores can be compared and models weighted. Each question's name carries the month its window opens, for example the Ethiopia conflict-deaths question for the window opening in November 2026. A question created once keeps its wording and dates. When the same window is forecast twice, the latest production forecast is the one that counts everywhere Fred learns from or reports on forecasts; earlier forecasts stay stored.

## 5. Forecasting

### What the models see

Each question gets one prompt, the same for every model on its track. It is built with the fixed instructions first and the country's data last, so providers can reuse the shared part at a discount. It contains:

- the question, its six months and its size bands;
- the hazard-specific reasoning guidance;
- the historical record for the question's own measure, from the source that will grade it;
- a base-rate block (below);
- the regime-change result and the guidance that goes with it;
- the context feeds marked in Section 2's table;
- the horizon scan's web evidence;
- the counter-evidence check, where eligible and in the half that sees it;
- calibration advice, for the half of questions that receive it (Section 8).

**Base-rate blocks.** For conflict deaths, the prompt shows a starting distribution for months 1 and 6: where the count stands in the last complete month and how far counts like it have moved over the same number of months, in that country or in countries at a similar level. The models are told to copy it as their prior and to argue every change from it. For flood, cyclone and drought people affected, the prompt shows the resolution machine's own base rates: how often the hazard struck in each of the six months, how large it was when it did, where those figures came from, and the rule that will grade the answer, written out from the machine's rulebook. A country the machine never examined gets no block. For food crisis, the prompt shows the Phase 3+ history over a stated window and FEWS NET's projections, labelled as projections. For yes/no questions it shows how often an orange or red alert was raised in each calendar month over the full GDACS record, and says when that record is too short to give a rate. GDACS often publishes a drought alert weeks or months after the month it covers, so the four most recent drought months are marked provisional: an alert may still come, a blank one is not a quiet month, and the rates leave them out.

**Hazard guidance.** Each hazard has its own reasoning notes: for conflict deaths, ceasefire dynamics and tail risk; for floods, seasonality and sudden peaks; for cyclones, that months are either a landfall near people or nothing, so probability belongs at zero and in the upper bands; for conflict displacement, the ladder of sources it is graded on; for food crisis, that gaps in FEWS NET's cycle are not improvements.

**The conflict-death prompt on the ensemble track.** These questions get a rewritten prompt. Its starting distribution is the reference pool, the one the published forecast is built on, rather than one drawn from the last count alone. The guidance is shorter: no update is a complete answer, probability goes to the highest bands only for a named and dated development, and the regime-change flag appears as facts with the record of how often such flags were followed by a rise. In place of a trend percentage the models see the last twelve counts and how unusual the latest change is for that country. Every model gets the same text. If any part of the rewrite cannot be made for a question, for example because the country has no reference pool, that question goes out whole in the older form and the health report counts it. The single-model track keeps the older form.

**Regime-change guidance.** For half of full-ensemble questions other than conflict deaths, chosen by a fixed rule on the question's name, a flagged regime change comes with the older instruction to widen the forecast or rebut the flag. The other half are told to move the forecast in the flagged direction, by an amount matching the flag's likelihood and size, and to stay about as concentrated as the historical starting point. The two halves are compared once each holds ten scored questions. Every model must explain in a sentence beginning "RC:" what was flagged and how it affected the forecast.

### Track 1: the ensemble

Track 1 questions go to four models: Claude Opus 5.5 (Anthropic), GPT-6.1 Sol (OpenAI), and Gemini 4 Argon and Gemini 3.8 Flash (Google). Each model's thinking effort is set explicitly. Before a run starts, Fred asks each provider a small question; a provider that refuses (for example because its spending limit is reached) is left out of the whole run, and the health report says so.

Each model returns a forecast and a **reasoning trace**: the starting distribution and why, each piece of evidence that moved it with the exact shift in probability, a point estimate, and whether it accepted the regime-change flag. Fred checks the trace on three counts: whether the starting distribution matches the base rate the prompt showed, whether each shift sums to about zero and adds up to the next distribution, and whether each shift's stated size (small, moderate, large) matches its actual size. It records a quality score (40% start, 40% arithmetic, 20% size) and never rejects a forecast for it. Track 1 traces must list at least two updates, except on conflict deaths, where none is a complete answer; Track 2 needs only the start and the regime-change verdict; yes/no answers carry no trace. The traces feed the calibration advice and the analysis package. An answer whose explanation is malformed is kept if its forecast block can be recovered.

The members' forecasts are combined in two ways: an average and a Bayesian pooling that treats each answer as evidence. Both use the calibration weights where a hazard and measure has earned them (Section 8). The average is the published forecast: it scores better overall than the Bayesian pooling, which is kept beside it as the weighted blend. Each member's own forecast is stored and scored too. Every page, report and package that shows "Fred's forecast" picks the pooled forecast by one list kept in the configuration (the average, then the Bayesian pooling, then the Track 2 model); for conflict deaths the list names the anchored forecast (below) on both tracks, and for food crisis on Track 1 it names its anchored forecast (below) for questions whose window opens in February 2027 or later. An entry can carry a start month, so a switch decided now takes effect on the run it names without anyone editing the list again. Each run records which pooled forecast stood as its own, so a later change of list never rewrites what was published. Track 1 questions also get scenario narratives (below).

### The published conflict forecast and the prompt lanes

For conflict deaths, the published forecast is the **anchored forecast**, from the December 2026 run. It mixes the members' average (on Track 2, the single model's answer) with a reference distribution built from the country's own record: three quarters the shares of its last twelve months, one quarter how counts of a similar size moved over the same gap. How much weight the models get is fitted each month on resolved questions, separately for the first month, the second, and months three to six. With few questions the fit is pulled toward a starting weight: none on Track 1, where on every horizon the models had added nothing to the reference, and one quarter on Track 2. Leaving each month out in turn, the Track 1 setting beat one quarter on all months and on months that moved. 

The weight the models **earn** this way is not always the weight they **carry**. In any anchored forecast Fred publishes, the models carry at least a quarter, by design, because the purpose of Fred is to use the models. This minimum was chosen knowing its price: on past Track 1 conflict questions the reference distribution alone scored better, and a quarter for the models made the error about 5% larger. The fit itself is never changed by the minimum, and the report says plainly where the minimum, not the record, set the share. Beside each published figure Fred scores an unpublished twin on the earned weight alone, so the price is measured every month.

A question with no reference distribution keeps the ensemble forecast, and the run counts how often that happens. The ensemble forecasts are still made and scored, and the published figure is watched against them: if it is clearly worse after forty paired questions, the change is proposed for reversal. A version built on an older reference, and every past run replayed with weights known at the time, are scored beside it. The second is a set of **prompt lanes**: the same model answers the same question again under a rewritten prompt. One lane changes only the starting distribution to the reference one; the other is the rewritten conflict prompt described under "What the models see". On Track 1 that prompt is now the normal one, so its lane is not run there and is not paid for twice; instead Claude Opus 5.5 is also asked the older prompt, which is how the change is judged. Lanes run on Gemini 3.8 Flash and, on Track 1, on Claude Opus 5.5, as the rule below decides. Each lane is compared with the same model's answer to the rewritten prompt on the same question, wherever that answer was given.

Five more lanes each change one thing in the rewritten prompt, so each effect can be read on its own against it as well as against the normal answer. In the **move** lane the model does not write a distribution at all: for the first and third month it gives the chance that the count lands two or more buckets below the starting distribution's most likely bucket, one below, in it, one above, or two or more above, and Fred reshapes the starting distribution to match, keeping its shape inside each range and returning to it by the sixth month. In the **dated** lane a cheap model first dates every news item, and the forecaster sees the evidence in three groups: what ACLED has already counted, what came after, and what is undated or about the future; an update must cite an item from the second or third group. The **hit-rate** lane shows, beside the CrisisWatch entry, how often deaths rose a bucket within three months after that kind of tag in countries of the same size, reads the outside forecasts against their own history, and notes that the counter-evidence search looks only for reasons the flag is wrong. Two **blind** lanes see either the counts and starting distribution alone or the text evidence alone, with only the most likely bucket named, so the gain from the text can be measured. The **short** lane uses a three-step method, once at the model's usual thinking level and once a level lower. Which lanes run live is decided afresh each run, per track and per model. A lane, the two first lanes included, may run on a track only if, on past questions on that track, it was not clearly worse than the reference pool Fred publishes, both over all months and on the months that moved; one that was clearly worse on either does not run there, however well it compares with the rewritten prompt. A lane that passes runs on the model the past questions were tried on, best first by how it compares with the rewritten prompt, until a cap of 8 dollars a run is reached; the older prompt on Track 1 is paid for first. A lane with no past-question evidence of its own on a model and track, which is every lane on Gemini 3.8 Flash (its makers do not say when its training data ends) and every lane that runs live only, may run only on Gemini 3.8 Flash on Track 2, within 1.50 dollars a run.

Four lanes added in December 2026 change what the models see and what they are asked. The **count history** lane shows how ACLED's count has behaved in the country (how often it stayed in its band, rose or fell after one, three and six months, its usual monthly swing), lists the five past months most like the latest one with what the count did in the three months after each, and says that the question resolves on ACLED's tally, which follows what is reported and coded rather than the true toll. The **track record** lane shows each model its own last six resolved forecasts for the country beside the reference distribution's score on the same questions, or its record across all conflict questions where it has fewer than three; only forecasts resolved before the forecast date appear, and because that record cannot be rebuilt for a model that was not live then, it runs live only. The **change only** lane asks only the move question of the move lane, from evidence dated after the last month ACLED has counted or about the future (the rest is left out, not labelled), with the early signals and the estimate of the month in progress beside it; a second version adds the count history and the track record. All four are judged on all months and on the months that moved: a lane that beats the rewritten prompt overall but loses to it on months that moved is not promoted. A lane that cannot be tried on past questions runs only within the small budget for lanes without evidence.

Which conflict-death questions go to the ensemble is decided by the regime-change flag for runs whose window opens before February 2027, and by **uncertainty routing** from the 13 January 2027 run on. Uncertainty routing ranks the questions by where the reference distribution is least sure (little weight on its most likely band, a recent count near a band edge, a volatile year) and sends the same number to the ensemble as the flag would have. Replayed on past questions it sent 84% of the questions whose count left its band to the ensemble, against 58% for the flag. It sends the ensemble where the baseline is weakest; it is not a detector of onset or escalation (Section 8, "Onset and major escalation"). Until twenty routed questions a track have resolved, the models' weight in the published figure is fitted on the questions the flag routed, so the two groups are never mixed.

### Track 2: the single model

Track 2 questions go to Gemini 3.8 Flash alone, with the same prompt minus the requirement for a full reasoning trace. They get no scenarios. The forecast is stored under a single fixed name, whichever model is behind it, so its record continues across model changes. Track 2 reflects a practical judgement: when the base rate is expected to hold, one capable model is enough.

### Yes/no event questions

A yes/no question asks for the probability, month by month, that GDACS raises an orange or red alert. Its prompt carries the historical alert rate for each calendar month (the same alert history, counted once per calendar month, reaches every prompt that shows it: forecasts on both tracks and Sibyl's starting pack; every run checks the history it sent for repeated months, for a timeline two countries share that the data tells apart, and for counts that disagree with the database), the months with recent orange or red alerts (one line per month), the current situation, the climate outlook and hazard-specific guidance. Track 1 members each answer, and their answers are averaged with the calibration weights; Track 2 uses the single model. Probabilities are kept between 0.001 and 0.999. An answer missing any month is rejected. At regime-change level 1 or above, each model must also say how it reconciled the flag with the historical rate. Yes/no forecasts are scored by the Brier score only, because the other two rules need a full distribution. On the dashboard they appear as probability bars by month.

For drought and cyclone events, and for food-crisis questions, an **anchored forecast** is also written from the December 2026 run: the pooled answer mixed with a statistical reference (Section 8), with the models' weight fitted each month on resolved questions and pulled toward none until they earn it. For events a reshaped version of the mix is tried beside the plain one, and the better of the two on past months is kept. One rule decides whether an anchored forecast is published: its reference must be no worse than climatology on its own test period, and, replayed on past runs as each forecast date stood, the anchored forecast must beat the published one with a range clear of zero. Food crisis passes on Track 1 and is published from the 13 January 2027 run, with the models carrying at least a quarter. Cyclone events pass too, but there the models had earned no weight, so the published figure would have been the reference with no model in it; the owner turned that switch down, and the published figure stays the models' average, watched against the reference. Drought events do not pass. A switch is proposed for reversal if it is clearly worse after forty paired live questions.

### Batches and prompt caching

The monthly forecast runs through the providers' batch services, which answer within a day at half the price. The pipeline runs in four stages, pausing after each set of model requests and resuming when they are answered; a small watcher checks every few minutes and starts the next stage. Requests sent in a batch are identical to those sent one by one, so the forecasts do not change. A request a batch fails to answer is re-batched first, and only then asked one at a time at full price. Fred also marks the fixed part of each prompt so providers can reuse it, which cuts the price of reading it again.

### Scenarios

For Track 1 questions, a model writes short scenario narratives describing plausible paths to different parts of the forecast. They help readers see what a regime shift would look like in practice. They are not forecasts and are never scored.

## 6. Sibyl

Sibyl is a second, independent forecaster. Where the main track reasons over the data Fred has gathered, Sibyl sends a research agent (Claude Opus 5.5 with Brave Search) to the open web to build its own picture. When the two disagree, the question deserves a closer look.

### Which questions

After each horizon scan Sibyl takes 15 numeric questions: conflict deaths, flood and cyclone people affected, and food crisis. Yes/no questions are never included.

- **13 flagged questions.** Each must carry a regime-change flag of level 1 or above (level 2 or above for cyclones). The strongest flags come first, then the most volatile. Conflict gets four to seven, drought two to three, floods one to two and cyclones at most one; slots a hazard cannot fill go to conflict, then drought.
- **2 controls.** Conflict-deaths questions with no flag, chosen by a fixed rule on their names. They show what Sibyl does where nothing is expected to move.

The controls are worked first, so a budget or time cut always drops the extra picks. If too few questions qualify, Sibyl forecasts fewer.

### How a Sibyl forecast is made

1. **The reference.** Sibyl builds its own prior from the question's history. For conflict deaths it mixes the last twelve months' spread of counts (three parts) with the moves seen from the current level (one part). For floods and cyclones it uses each calendar month's own record. For food crisis it mixes "the last figure persists" with the last three years.
2. **The resolving source's latest reading.** Before the trials start, Sibyl reads the source that will grade the question once and shows every trial what it says: ACLED's count for the month so far, the newest Phase 3+ figures and FEWS NET projections, or the last six months of reported figures with recent GDACS alerts.
3. **Two research trials.** Each trial starts from the reference and researches step by step, up to twelve steps of up to three searches or page reads each. After every step it restates its whole belief: its forecast, the evidence for and against, and what it still does not know. Each trial follows a research plan (how the question resolves, the latest figures, drivers, calendar, reversion and disconfirming evidence) and must read five distinct documents before it may submit. The first trial is also shown a starting pack of Fred's structured feeds (marked in Section 2's table; never the main track's own research or forecasts); the second is not. Each trial submits two distributions, for months 1 and 6: the chance of zero, and the 5%, 25%, 50%, 75% and 95% points if not. The months between are a mix of the two.
4. **A reconciler, when the trials disagree.** If the two trials' month-1 forecasts differ by more than a set amount, a third trial is shown both trials' forecasts and evidence, must name the facts they disagree on, and must search on exactly those points before forecasting. It counts as one more trial with equal weight.
5. **Pooling.** A trial counts only if it finished with at least three successful searches and two documents read. The valid trials are averaged into one distribution, which widens when they disagree. When three trials are valid, a trial whose middle estimate is far from the others is left out; with two it cannot be judged, so the rule only acts when the reconciler ran. A forecast resting on a single valid trial is labelled as such. If no trial is valid, nothing is published.
6. **The published forecast.** For each month Sibyl publishes half its reference and half the pooled trials. Once twenty resolved questions carry both parts' scores, the reference's share is refitted each month, choosing a quarter, a half or three quarters, pulled strongly toward a half. The result goes into Fred's size bands and is stored beside the main forecasts, so the same scoring grades both.

A control runs a single trial without the pack.

### Keeping it honest

In retrospective tests every search is capped at the forecast date, later material is filtered out, and the sources Fred grades against are blocked. In live runs the outcome does not exist yet, so those sources count as evidence like any other. Every page Sibyl reads is opened only if its address resolves to the public web.

### Cost and time

Measured on a recorded trial, a flagged question costs about $1.30 and a control about half that; the stated figure the run is held to is $1.40 a question. The run stops starting new questions at $25, or at $2.50 for any one question, and after three hours; the question in progress finishes, and the rest are recorded as skipped. From the third question on, Sibyl compares what it has spent per question with that $1.40, warns above one and a half times ($2.10) and stops starting new questions above two and a half times ($3.50). A test fails if a code change would push the measured cost more than half above $1.40. Long documents are condensed by a cheaper model (Claude Haiku 4.5).

### Feedback and learning

After each scoring round, Fred checks Sibyl's record on the questions it researched: how often the outcome fell inside its 10% to 90% range, below it and above it, how it handled "exactly zero", and whether its middle estimate beat the reference's. Each question counts once, however many of its months have resolved. A finding becomes advice only when it is clear beyond chance and rests on at least 20 resolved questions for the hazard (or 20 across all hazards). The advice is built from fixed sentences, not written by a model. Each line gives the evidence with its count, then one proportionate change; for example, that the outcome fell below the 10% point seven times in 24 questions against two or three expected, so the low end should come down. It names no country and never mentions the other forecasters. It is shown to half of Sibyl's questions under "YOUR TRACK RECORD", right after the reference, framed as feedback to weigh and never as a target, so its effect can be measured once each half holds ten scored questions. It is never shown in retrospective tests, because it was learned after the forecast date.

Sibyl also writes a short post-mortem on each newly resolved question, labelled with up to three failure types from a fixed list of seventeen. Once a hazard has eight notes, Sibyl is asked for general lessons; a lesson is kept only if it rests on three notes and names no country or year. The lessons are shown to the same half of questions as the advice. This costs at most $5 a month.

### Measurement

Fred scores more than Sibyl's published forecast. It scores the reference alone, the pooled trials alone, each trial alone, and rearrangements of the same trials at no extra cost: fixed reference weights of a quarter, a half and three quarters, a weight that grows with disagreement, the pool without the reconciler, and the pool without its outlier rule. For floods and cyclones it scores separately whether any report appeared and how well the size was placed. Each comparison reports "not yet" until twenty questions have resolved.

**A second model on the side.** Each researched question gets one extra trial on GPT-6.1 Sol, run after all the normal trials and dropped first when money or time runs short. A second pool with that trial added is scored against the same outcomes and never published. The test ends after April 2027; adopting the model would be the owner's decision.

**A critic on the side.** From January to June 2027 each researched question also goes through a debate, after the second model's trial. A critic on GPT-6.1 Sol is shown the question, Sibyl's forecast and the evidence its trials recorded; it may make two searches of its own, then gives its own forecast and a short list of factual objections, each naming its evidence. Sibyl's model then keeps or revises its forecast and says which objections it accepts. Each round uses a new critic that has not seen the earlier critics' arguments. The debate stops when the two forecasts are close or after two rounds. The final forecast is mixed with the reference exactly as Sibyl's is, scored against the same outcomes and never published. Fred also records how many rounds were used, how often the two converged and how much of the gap each side closed, because a forecaster that gives way to every critic is no better for the debate. The debate has its own limit of $6 a run, takes the flagged questions with the strongest flags first, and stops before the second model's trial would. Self-critique with one model has shown no gain in other forecasting bots; gains were seen only when the critic came from a different model family, which is why the critic does here.

**The pack.** The trial shown Fred's data is compared with the one that was not, on the same question: how far each moved from the reference and how much it read (from five questions), and which did better (from ten scored questions).

Each run also reports how it researched: documents per trial, the share of trials that fell short of five documents, steps and searches per trial, and the share of documents from Wikipedia. Everything a trial read is stored with its address, time and a fingerprint of its text, in Fred's working database only, because the text belongs to its publishers.

### Record so far

In the November 2026 scoring round, 47 scored questions had a Sibyl forecast and 28 could be paired with the ensemble on the same forecast run. On those, Sibyl and the ensemble were level: Sibyl was sharper on conflict deaths, but no difference was clear at that sample size, and a simple "same as last month" forecast beat both on most conflict pairs. Those questions were researched under the older three-trial design. On conflict deaths, against the reference distributions in December 2026, Sibyl was level on 15 resolved questions, and an even mix of Sibyl and the reference scored best; twenty questions are needed before deciding whether to blend Sibyl into the published figure.

### On the dashboard

The Sibyl page shows each run's coverage, cost and research measures; a table of questions sortable by how far Sibyl's forecast differs from the main track's; each question's two distributions overlaid, with every trial's step-by-step reasoning; and a Calibration tab with Sibyl's record, advice, failure labels and experiment results. A forecast carried over from an earlier run of the same question says so, with its date.

## 7. Grading outcomes

### General rules

Each month of each question is graded on its own against that calendar month's figure. Month 1 is graded against the first window month, month 6 against the last.

A month can end three ways: **graded with a figure**, **graded zero**, or **left ungraded**. Fred grades a month zero only when the source's silence can mean zero. For conflict deaths and yes/no events it can, because ACLED and GDACS cover the world continuously; even then, a month is defaulted to zero only if the source has data for that month somewhere, and for conflict deaths only if the country has ever appeared in ACLED. For people affected and food crisis, a missing figure means "unknown", and the month stays ungraded. Ungraded months are left out of scoring, so a question may be scored on fewer than six months.

A month is graded only once it has ended, and only if some source holds data that recent; a grade written too early by an earlier run is removed with its scores. Grades can change while sources revise: Fred keeps the first grade and later readings beside it, and scores against the latest. Any grade that a later rule no longer supports is removed, with its scores.

### Conflict deaths

Conflict deaths are graded on ACLED's monthly count of deaths across all event types: the same series the prompt shows and the reference forecasts are built from. A month counts only once ACLED's releases have covered all of it. Fred keeps the first reading and readings about two and three months later, because ACLED revises its counts.

### Conflict displacement

Conflict displacement is graded on a ladder, taking the first source that has a figure for the month:

1. **IDMC's recommended monthly figure for conflict**, once 90 days have passed since the month ended. By then most of a month's figures have arrived.
2. **A figure of people newly displaced by conflict that OCHA, a UN agency or a government stated** for that month in a ReliefWeb report, available 30 days after the month ends.
3. **The rise in IOM's count of conflict-displaced people** between two survey rounds no more than 35 days apart, credited to the later round's month. People who returned home in between reduce it, so it is a floor, and it is labelled as one wherever it appears; a month graded on it is scored as a floor (Section 8).

A lower source never overrules a higher one. If two sources differ tenfold, the higher one stands and the month is flagged for a person to check. A month is graded zero only for a country IDMC reports in most months, and only when a later IDMC report brackets the gap; otherwise a missing month stays open.

**Reading ReliefWeb for displacement.** Each month, for every listed conflict country, Fred reads up to 15 ReliefWeb reports from international organisations and governments, those most likely to state new displacement first (situation reports, flash updates, displacement alerts). A small model (Claude Haiku 4.5) transcribes each stated figure with its exact quote, whether it is new displacement or a running total, its cause and its period. A figure is kept only if its quote is in the report, it is new displacement caused by conflict, and its period falls inside one calendar month; a figure about a different month is credited to that month. Households are converted to people with a stated multiplier. This reading has its own monthly budget of 2,000 calls (about $4). A monthly report shows where figures are lost, reason by reason.

**Scoring classes.** Displacement months are labelled as they are graded. A country IDMC alone reports in most months is **scored** like any other question. A country that qualifies only once the OCHA and UN figures are counted is forecast and graded as usual, but kept out of the model weights, advice, corrections and headline skill until six of its months have resolved. Forecasts for countries reported only now and then, made before October 2026 when they stopped being asked, are **indicative**: published and graded but never used for learning. The dashboard and monthly report say so in plain words. Fred keeps the reading of each displacement month at about six and nine months after it ends, because IDMC's figures keep arriving.

### Floods and cyclones: the resolution machine

Flood and cyclone people-affected questions are graded by Fred's **resolution machine**, which grades each country, month and hazard in two layers.

**Did anything happen?** A cyclone is detected when a storm of tropical-storm strength (34 knots) passes within 200 km of the country. A flood is detected when GDACS raises an orange or red flood alert for the country. If there is no detection, Fred searches ReliefWeb for a report of the hazard whose main country is this one. No detection and no report gives a confident zero, stored with the evidence of absence. A report without a detection proves the month was not quiet but not that the hazard struck; such a month counts as an event only if layer two finds a figure, and otherwise is left undecided. If ReliefWeb cannot be read, no zero is given.

**How many people?** The machine takes the figure from the highest rung of a fixed ladder that has one: EM-DAT (not read at present), then figures stated in ReliefWeb reports, then IFRC GO, then IDMC displacement figures as a floor. ReliefWeb figures are read by a small model and kept only if the quote is in the text. A figure must be about the cell: the report's main country must match, and the figure is dated by what its own sentence says, so a sentence about the 2022 floods cannot grade a 2026 month. A figure about another hazard or an earlier event is rejected, a stated count of people beats a household conversion of the same sentence, and one figure answers one hazard only. Every figure is checked against the country's population and, for cyclones, against three times what GDACS estimated was exposed; a figure that breaks a ceiling is kept and flagged, never rewritten. GDACS's exposure is never published as an answer.

**Timing.** Before the 60-day freeze, a cell with no figure yet is left blank, not graded "no data", because EM-DAT, IFRC and ReliefWeb figures arrive late. After the freeze a cell with no figure is "no data" and flagged. Grades written before the freeze are provisional and may be revised; after it they are final, and any later attempt to change them is logged, never applied. A month still in progress gets no answer for any hazard.

**Grading the questions.** A graded figure or zero grades the forecast, provisional or not; if the machine revises it before the freeze, the next grading run uses the revision. Where the machine has no answer, the month stays ungraded: Fred does not fall back to IFRC, which the machine has already read. A displacement figure that wins the ladder grades the month, and every record of it says it is a floor. Since November 2026 such a month is scored as a floor too: the forecast is judged only on whether it expected at least that many people (see Section 8).

**The rulebook.** Every threshold (the 200 km buffer, the alert level, the ladder's order, the tenfold disagreement test, the 60-day freeze) lives in one reviewable rulebook. The prompt's description of the grading rule is written from it each time, so a changed threshold reaches the models on the next run.

**History and base rates.** The same machine is replayed over the past, a little each night: cyclones from 2000, floods from 2010, droughts from 2017. Because those months are long frozen, the replay only fills gaps. From it come two base rates per country and calendar month: **how often** the hazard occurred (counting only years the machine actually graded, and published only with three years of evidence) and **how bad** it was when it did (percentiles since 2015, with the mix of sources behind them, including the share that are displacement floors). These are the blocks the forecasting models see (Section 5).

**Checks on the machine.** A one-page scorecard covers the last twelve frozen months: the share of cells graded per hazard against an 80% goal and the IFRC-only baseline, divided by every cell the machine examined. A hazard it has not examined reads "not assessed", not 0%. Flood detection is compared with the Dartmouth Flood Observatory's hand-curated archive for the years before the machine's own flood history begins; countries where the archive found far more floods are listed for a person to investigate. The archive never triggers a hazard or supplies a figure. The scorecard's worked examples are drawn with a fixed seed, so a reviewer can regenerate the same page, and where the machine falls short it states the shortfall rather than loosening a threshold. Every grade carries its provenance: what was queried, what was found, when, and which rule fired. A source that could not be read is recorded as unread, never as empty.

### Drought and food crisis

**Food-crisis questions** are graded on the number of people in IPC Phase 3 or worse in FEWS NET's current-situation analysis covering the month, else the IPC's. FEWS NET publishes a range, and Fred grades on its lower end; its ranges almost never straddle Fred's band edges, so the band is right even when the figure sits on a band's lower edge. Projections are shown as context and never grade anything.

**The machine's drought grades** are a trial and grade no question. Drought has no event day, so the machine skips the ladder and takes the rise in the Phase 3+ population since the previous analysis, floored at zero. It counts that rise as drought impact only where an independent drought indicator agrees (crop-stress hotspots, a high chance of a dry month, or the water-balance index); otherwise conflict- or price-driven hunger would be filed as drought. A zero needs at least two indicators to have answered. A country with no earlier analysis is graded "no data", because a standing total is not a monthly rise. The same rise is repeated in every month the analysis covers, and the record says these must never be added up.

### Yes/no events

A yes/no month is graded "yes" if GDACS raised an orange or red alert for the country and hazard, and "no" otherwise. Because GDACS places drought alerts into past months for up to about three and a half months, a drought month is graded only 120 days after it ends; flood and cyclone months are graded on the first run after they end. Fred keeps the first reading and readings two and three months later.

## 8. Scoring, benchmarks, calibration and advice

### How scores are computed

Every graded month of every forecast is scored by three rules. The **Brier score** sums the squared gaps between the forecast probabilities and what happened (0 to 2 for banded forecasts; lower is better). The **log score** is the negative log of the probability given to the band that happened, and punishes confident misses hard. The **ranked probability score** compares the cumulative forecast with the outcome, so being one band off costs less than five (0 to 1). Yes/no forecasts get a Brier score from 0 to 1 only. Brier scores for banded and yes/no forecasts are never averaged together, because they sit on different scales.

**Months known only as a floor.** A conflict displacement month graded on a DTM rise, and a flood or cyclone month graded on an IDMC displacement count, says only that at least so many people were displaced or affected. Scoring such a month as the exact answer would reward forecasts that bet on the floor and penalise those that put weight above it, where the true figure lies. These months are scored only on what is known: whether the forecast expected at least that many, under three separate scores of their own. A floor in the lowest band states nothing and is not scored. These scores are never averaged with the ordinary ones, appear on their own line in the Track record page's Benchmarks tab, and are kept out of the model weights, advice, corrections and band centres. The prompts tell the models that such a month is judged only as a floor, so they forecast everyone affected, not the displaced alone.

Each question counts once, by its latest production forecast. Test runs never count.

### Benchmarks

Fred scores simple reference forecasts on the same questions every round:
- **climatology**, the historical base rate;
- a **flat** forecast;
- **"same as last month"**, for conflict deaths, conflict displacement and food crisis;
- for conflict deaths, the **level-and-spread** distribution the prompt shows, a **twelve-month record** of counts, a version using only moves from the current level, and a pool of these;
- **ViEWS**, whose point forecasts of conflict deaths are turned into distributions over Fred's bands (an indicative comparison, since the spread is Fred's assumption).

Four more conflict-death references were added in December 2026, each scored and never shown to a model:
- a **count-based** reference, which moves last month's death count by the proportional changes the country has seen, so that 480 deaths and 120 deaths are no longer treated alike because they share a band; a version takes those changes only from months of a similar size;
- a **second reference pool**, three quarters the twelve-month record and one quarter the size-matched count reference. Replayed over five years of history at the timing Fred forecasts, it beat the first pool at every horizon, by about 2% where conflict is active. Tested again with its settings chosen on outcomes up to 2023 and frozen, it still beat the first pool on 2024 to 2026 outcomes where conflict is active, and did no worse on months that moved; it uses three size groups (none, fewer than 100 deaths, 100 or more). It is the reference the published conflict forecast starts from;
- the pool rebuilt with an **estimate of the month in progress**, weighted by how much of that month ACLED already holds. The estimate is tested each month on past months: what ACLED holds today for the first twelve days of a month, against the whole month, scored beside "same as last month". Two methods are compared, the counts so far plus the usual rate for the rest of the month, and a fitted version that can also read early signals. The one that does better over all months is used, unless it is clearly worse on the months that moved by more than it gains over all months; on the record to November 2026 that is the first method. The test flatters both, because on the 13th itself fewer events had been reported than ACLED holds for those days now. A rule decides from live months only: once this pool has beaten the second reference pool over 60 months, by a margin clear of chance and with the months that moved as a check, the follow-up proposes building the published conflict forecast on it;
- the pool **tilted by the regime-change flag**, by exactly what that flag has been worth on past questions and no more.
Three references outside conflict were added in December 2026, also scored and never shown to a model:
- a **drought event reference**, a fitted chance of a GDACS orange or red drought alert built only from what was known on the forecast date: the alert state of the last month old enough to be complete, any alerts already published for the months since, how long since the last known alert, how often in the last year, the country's usual rate for the calendar month, and the El Niño index, with recent years weighted more. Read as each forecast date stood, it beat climatology on 2025 and 2026 history and on the months Fred has forecast since August 2026;
- a **cyclone event reference**, the country's calendar-month rate pulled toward its basin's and adjusted for El Niño by basin. It ties climatology, and is better calibrated than Fred's own forecasts were where it gives more than half;
- a **food-crisis projection reference**, the latest FEWS NET or IPC projection for the month spread by how wrong projections of that age have been, else the latest figure. On 2024 to 2026 outcomes it beat climatology and "same as last month".
Every forecast of each hazard and measure is also scored on one table against these references and the published forecast, split by whether an alert came or the band moved, with the sample each verdict still needs.
Skill against a reference is reported only on the months both scored, and with a range. References are never weighted or advised.

### Correcting each model's lean

Fred works out a correction for each model family's known lean, and scores it without using it. For each family, hazard and measure, Fred compares the probability the family put on each band with how often outcomes landed there, shrinks that comparison heavily toward "no correction" when it rests on few questions, and caps it. Nothing is fitted below ten questions. The corrected forecast is stored and scored beside the original, and the original goes into the ensemble. Tested on countries and months held out of the fitting, no correction kept a gain, and those for food crisis and for people affected by floods made forecasts worse. A correction would have to beat the original on months it was not fitted on before it is used.

For conflict deaths a second correction is tried on the side. It reads each forecast against the band the model's starting distribution put most weight on (two or more below, one below, on it, one above, two or more above), because the fault is spread around each country's own centre, not fixed to a band. On past questions every model put too little weight on that band and too much two or more bands away; leaving out each month in turn, the correction cut the ranked probability score from 0.076 to 0.063, where the per-band correction reached 0.072. It is stored and scored beside each forecast, never used.

### Calibration weights

Each ensemble member gets a weight per hazard and measure from its recent Brier scores, with older months fading (a twelve-month half-life). Weights need twenty scored questions; below that, members count equally. Both ensemble combinations and the yes/no average use them. A new version of a model family starts from its predecessor's record, counted as ten questions, and builds its own; a retired version drops out. A model can also run as a shadow, scored but never counted, until it earns a place. The weights are computed separately for each hazard and measure, because a model good at conflict deaths may be poor at floods, and yes/no questions form their own pool. Aggregate forecasts, Sibyl and the reference forecasts are never weighted; weights cover the ensemble's own members only.

### Calibration advice

After each scoring round, Fred writes advice on where forecasts have been miscalibrated, for each hazard and measure and for each model. Advice is written as observations, not orders ("you assigned 9%; outcomes landed there 34% of the time") and asks the models to treat them as tendencies to check. It leaves out what the prompt already settles: where conflict-death models are told to copy the starting distribution, it does not argue with that. Findings measured under the older conflict-death prompt are not shown beside the rewritten one. A model gets its own note only after twenty distinct questions; until then a new version is shown its family's findings, labelled and faded. A hazard with no advice gets none, never another hazard's.

Half of all questions, chosen by a fixed rule on the question's name, get no advice at all, so its effect can be measured; the two halves are compared once each holds ten scored questions. A question meant to get advice that had none to give is recorded as such. In October 2026 no kind of question yet had advice to test.

### What a signal has been worth

Fred counts what its signals have meant for conflict deaths, in tables no prompt reads yet. Across 53 past questions, an upward regime-change flag was followed by a rise of at least one band 14% of the time, against 13% expected without it: no measurable effect so far. Nor does the flag separate movement from no movement: flagged questions moved at least one bucket within three months 35% of the time, unflagged ones of the same size 40%. CrisisWatch tags are counted the same way, by size of conflict and months ahead, against untagged countries of the same size; the thirteen editions held are too few to say much. The direction of the VIEWS and conflictforecast.org forecasts, read against each source's own earlier forecasts rather than as death counts, has not yet shown any value either.

### Onset and major escalation

Fred defines two events it most wants to see coming. An **onset** is a year below five deaths a month followed, within three months, by a month of 25 or more. A **major escalation** is two consecutive months at least two bands above the country's six-month middle. A single such month is a spike, counted apart. Over Fred's ACLED history (forecasts from January 2019 to July 2026) there were 16 onsets and 21 major escalations; only 4 and 9 fell from 2024. Every signal Fred holds was scored as an alert for them, fifteen alerts a month. The reference distribution's own probability catches about two thirds of onsets and three quarters of escalations, with one or two alerts in a hundred right. The routing measures do no better. The regime-change flag, conflictforecast.org, VIEWS and CrisisWatch have too little stored history to be judged, and no signal yet beats the reference distribution.

Fred also stores new signals as monthly country features, each read only as of the forecast date: the shape of violence from ACLED events since 2018 (event types, how many regions see fighting, armed groups and those new to the country, attacks on civilians, strategic moves), violence in neighbouring countries and near the border, conflictforecast.org's past forecasts, scheduled elections and deadlines taken from CrisisWatch, and stress from drought and food insecurity. Each is scored the same way, and also beside the reference distribution, to see whether it adds anything to it. Each group has been judged on two test periods, the recent years and the longer history, 324 tests in all. None catches more onsets or escalations than the reference distribution. Drought and food stress and conflictforecast.org's past forecasts are dropped. The ACLED features and neighbours' violence are kept to watch: on the longer history several add a little beside the reference on major escalation, but not in the recent years, which hold too few events to tell. CrisisWatch's past is too short to test until about five years of editions are held. A signal would be tried in shadow only if it had ten events of a kind in its test years and added something beside the reference on both test periods; none does. None of these signals reaches a prompt or a forecast.

Fred also counts sources that may run ahead of ACLED's count: OCHA situation reports and flash updates that mention fighting, IOM's emergency tracking reports on sudden displacement, both counted by the day ReliefWeb published them, and NASA's satellite fire detections in the places where ACLED recorded fighting over the past six months, compared with the same places and month in earlier years so that seasonal farm burning cancels out. Each is compared with the country's own usual rate and read only as it stood on the 13th. They are scored against onsets and escalations, against months that leave the last month's band, and against rises of two bands or more, alone and beside the reference distribution, and they are offered to the estimate of the month in progress. The reports are read for every country ACLED covers, not only countries known to have had fighting, so the test does not use the outcome to choose its countries; each source is scored both as a change from the country's usual rate and as whether any report appeared, and no verdict is called until the reading reaches nearly every country. The reports have now been judged and dropped: across every country they catch fewer onsets than the reference distribution and add nothing beside it. The fire detections are still being read into the store and have no verdict yet. From the 13 December 2026 run, the fifteen countries whose conflict forecasts are least certain are also searched each month in their own languages; a model lists reports of new fighting, new armed groups or attacks in new areas, and only a report whose quoted line is found in a search result counts. That search has no history, so it is stored now and judged once enough months have passed. None of these reaches a prompt or a forecast.

These events are too few to test signals well. ACLED covers Africa from 1997 and other regions from later years, while Fred's death series starts in 2018. An optional longer history reads the earlier months from ACLED's events, is used only by these tests, and changes nothing a forecast reads; with it the tests can train to 2015, choose on 2016 to 2019 and judge on 2020 onwards. That longer history agrees with Fred's own series on 97.5% of the months both hold, and the rest are ACLED's own later corrections. It does not add events where they are needed: from 2020 there are 14 onsets and 19 major escalations, far short of the 60 a fair test wants. On it no signal catches more than the reference distribution, and the screen still does not pass.

### The escalation screen

Fred now combines those signals in a screen: for every country, every month, a calibrated chance of an onset or a major escalation in the next three months, from the reference distribution's own probability and the stored features. The features are chosen on 2022 and 2023 and judged on 2024 onwards, against the reference distribution put through the same steps. On December 2026 data the screen did not beat it: a little better on onset, with only four onsets to judge by, and worse on major escalation, where features that looked useful in 2022 and 2023 did not hold. It is refitted and rechecked each month.

A model also reads each month's CrisisWatch entry against a fixed checklist (new armed groups, troop build-ups, broken ceasefires, disputed elections, departing missions, attacks on cities, seized territory, calls to violence), and a yes counts only with a quote from the text dated inside the month. Each forecast run, the twelve countries the screen ranks highest are put to two models, who are asked whether escalation has begun where the numbers do not yet show it, and for their own chance. All of this is stored and scored and none of it reaches a published forecast. Two uses are built and switched off: adding conflict questions for the screen's top countries, and an escalation watch list in the monthly report. They switch on only once the screen beats the reference distribution and the owner agrees; the code checks both. Two further uses, giving those countries ensemble places and reshaping the upper end of the published forecast, are not built while the screen does not pass. Each scoring round lists the onsets and escalations of the past year and where the screen ranked each country the month before.

### Regime-change recall

A check on the 12th of each month reads what happened in the six months after each scan and asks, for the production reader and its shadow, how many real breaks each flagged and how many flags became breaks. A break is a month at least two bands above the middle of the country's usual range.

### The analysis package

After each scoring round Fred builds a package for analysis. For every scored question it pairs what went into the forecast (the exact prompt, each model's answer and reasoning, the scan's rationale and evidence) with what happened and every score. It explains each score: the base rate shown, the model's declared start and its final forecast are scored side by side, so a reader can see whether error came from the start or from the adjustments. It scores each claimed adjustment, tests whether regime-change flags were followed by the moves they predicted, lists large outcomes nobody asked about, compares every running experiment, and records which feeds each forecast saw and how old they were. It includes flat tables of scores and outcomes, the calibration weights and how they moved, the advice, and case studies of the best and worst scored questions with Sibyl's research inlined. A guide written for the reader explains the layout, the score scales and the known blind spots, and a small briefing folder holds summaries sized for pasting into a conversation. Any section that cannot be computed leaves a note saying why rather than vanishing. Written reviews built from it appear under Track record, in the Analysis reports tab.

### Experiments and the hindcast

The experiments register lists every running test with its hypothesis, the halves compared, the measure and the rule that will end it. After each scoring round the analysis package reports, for each one, how many resolved questions each half holds, the difference with its range, when the threshold should be reached at the current rate, and whether it is time to decide. Conflict-death comparisons are also split by whether the month left the bucket of the last month the forecaster could see: most months stay, so an average over all months is carried by them. Below ten paired months a split is reported and never called. A test running with no data, a half nobody registered, or a decision two rounds late is flagged.

A prompt change can also be tried on the past. The **hindcast** takes questions whose outcomes are known, sends the prompt they were actually sent to a model today, once unchanged and once rewritten, and compares the two. Only a model whose maker documents when its training data ends can be used, and only for months starting at least a month after that date; no search is allowed. Each rewritten prompt is also compared with the two reference pools, alone and pooled with them as the anchored forecast is. A leak test reads where the unchanged prompt gains on the forecast that was live: if it gains most on months that stayed in their bucket, or most when the outcome sat far from the distribution it was shown, that pattern is the one remembered outcomes would leave; a gain spread across months is read as the newer model being better. When its spending cap cannot pay for every question, whole questions are left out, drawn at random with a fixed seed, so every rewritten prompt is compared on the same questions. A hindcast can decide which rewritten prompts to try live; it cannot change the production prompt on its own. The unchanged prompt always means the older conflict prompt, which each run stores beside the one it sent. Its newest results are copied into the database by the next forecast run, where they decide which conflict prompt lanes may run and on which track, and rank those that may.

### The conflict scorecard

Every forecast of conflict deaths, from any source, is scored on one table: the published forecast, each model, the anchored forecasts, Sibyl, every reference distribution, and every rewritten prompt tried live or on the past. All are scored on the same resolved months, split five ways: all months, months that stayed in the bucket of the last month the forecaster could see, months that moved one bucket, months that rose two buckets or more, and onsets. Each is compared with the second reference pool and with the published forecast, with a range from resampling countries, together with the share of probability it put on what happened and on a rise of two buckets or more. Each comparison also states the smallest difference the present sample could detect and how many more months would be needed to detect a small one. Where the range spans zero and the sample is too small to see a modest difference, the table says it cannot yet judge, never that there is no difference. Onsets and major escalations are too few for statistics, so each is listed on its own with what every forecast gave it the month before. On December 2026 data the second reference pool beat the published forecast by 0.027 on all months; only one month had risen two buckets and none was an onset, so neither class can yet be judged.

## 9. The monthly report (the Interpreter)

At the end of each forecast cycle Fred writes a short report in plain language for readers with no forecasting background. It opens with the scan: how many countries were screened and how many went to each track. It carries at most five entries.

### What it covers

The report opens with three lines on what Fred cannot see, because the thinness of people-affected ground truth changes how every climate entry should be read.

**Potentially worsening situations**, split into climate hazards and conflict, holds forecasts that are both **unusual** (further from their own history than most of that month's forecasts of the same hazard and measure, so a change in one hazard's forecasts never changes another's tags) and **moving**: at the month of peak impact, either the middle estimate or the high-end figure sits above the historical one by at least a threshold, in people (or percentage points for a yes/no question). The threshold is the lower of an absolute figure and a share of the population, so small island states are not excluded. This list is ordered by how far the planning figure sits above the usual level, measured in multiples of the threshold for that kind of hazard (fifty thousand people, a million in crisis-level hunger, a hundred deaths, or the population share where lower), so hunger, floods, storms and conflict compete on one scale rather than hunger always leading because its numbers run to millions. The report states the gap as against the usual level, never as a change since the last run.

**Major impact but roughly stable** holds heavy burdens that have not moved: a real chance, in some month, of an impact large enough to act on. It is ordered by the expected burden as a multiple of the same threshold. The ordering never changes which forecasts qualify, only their order and so which five are printed.

Each conflict-death entry says how the figure was made. Where the models carry less than 15 per cent of it, the entry says the figure follows the country's own record and reports what the models argued only as their argument; otherwise it gives the models' share in words. The appendix explains the method once.

A forecast that is unusual but too small to act on goes to a **watchlist** at the back, a few lines for each hazard. Where a country's history is very thin, the comparison is fragile, so the entry is ranked lower and says so.

### Each entry

Each entry gives two figures in a sentence: the number to plan against in a named month and the number to hold contingency for, plus, where it matters, the chance that nothing is recorded. It names a decision and a deadline. The deadline is the month of peak impact minus the hazard's lead time (longer for drought than for a cyclone), and all deadlines are gathered on a calendar near the front. A deadline already past when the report is written reads "overdue since" that month.

### Other sections

- **A second reader**: where Sibyl disagrees with the main forecast and which way, whether its trials agreed, and one or two things it found that the main evidence did not contain.
- **Fred against the sector**: countries ranked by Fred and by two humanitarian severity indices, with the largest gaps. The report says the three measure different things.
- **What changed**: risks matched across months by country, hazard and measure, compared on the months two forecasts share, and labelled new or flagged for so many months running.
- **Escalation watch** (switched off until the escalation screen passes): the countries with the highest chance of onset or major escalation, each with how often the screen's past alerts at that level were followed by the event, its main reasons, and any model reading labelled as such.
- **How Fred did**: once outcomes exist, skill in the latest scored round, including against the historical average. It is written once a cycle; if a few outcomes are revised afterwards the report says its account predates them, and only a larger revision earns a new one. Below a set number of resolved questions the report declines to make a skill claim at all. Every printed skill figure has a range.

### How it stays honest

The model that writes the report (Claude Opus 5.5) never calculates. Every number is computed by Fred and substituted into the text afterwards. Probability words have fixed meanings, printed in the appendix. Every claim names the questions it rests on, linked to the dashboard. The system, not the writer, decides which situations appear and under which heading, and the writer is checked against that. Names and places in the text must appear in the evidence. A panel on the first page states the rules and the counts, and an appendix lists every question considered with its figures, so a reader can see why a country is or is not included.

The writing follows a house style: plain words, active voice, no unexplained jargon, a list of banned phrases, and no long dashes. Countries and hazards are named in words, never codes, and each entry describes the shape of its forecast in a sentence; the full distributions are in the appendix, with their bands written out ("1 to 9,999 people"). The printed version has a table of contents, the map on the first page, an issue line naming the forecast date and the months covered, and the limits of the data stated on page one.

Machine checks re-derive the numbers independently, check probability words against their bands, and reject stray numerals, em dashes and banned phrases. When the only fault is a country or place name the evidence does not hold, just those sentences are rewritten. A report that fails is corrected once; if it still fails, it is stored and shown behind an "UNVALIDATED" banner naming the failed checks.

### Where to find it

The report appears on the dashboard as "This month's forecast", with a map of where forecasts sit against their usual level (warm for more people than usual, cool for fewer). A PDF is attached to the public data release each cycle.

## 10. Dashboard

The dashboard serves two kinds of reader: forecasters who want the evidence, and decision-makers who want a summary of risk. A top bar holds This month's forecast, Countries, All forecasts, Track record and How it works; the system pages sit under How it works. A strip under the header on every page says these are machine forecasts under evaluation, not reports of current conditions. Below a tablet's width the same pages sit in one menu. A tooltip beside a term gives a plain explanation and, under it, the technical one.

- **This month's forecast** is the home page. It opens with one line for a first-time visitor saying what Fred is, with a link to How it works. Its title names the six months the forecast covers; under it come the report's headline, one sentence counting the countries looked at, the forecasts made and how many need attention, and when the forecast was made, and lists the forecasts that need attention: those forecast to get worse, each with what Fred forecasts, the conditions it rests on (kept apart from the forecast), a month-by-month strip marking today, the expected peak and the decision point, and those forecast to stay high, with one line saying the list is ranked against the size that would call for action for each kind of hazard (the sizes in a tooltip). Under the list, "Top forecast for each hazard" gives one card each for hunger, conflict, floods and storms (and drought alerts when the run has them): the forecast that best cleared Fred's attention tests for that hazard, or the one furthest above its usual level when none did, or a line saying there was no such forecast this month; each card says whether the forecast is also in the list above. A decision point is the peak month less the hazard's lead time; when that month has already passed the page says the decision is overdue and names the month, and when it is the month of the run it says this month. The page counts every forecast the run made, the same count All forecasts gives. Beside the list sit a map of forecasts against each country's usual level, a verdict per hazard on how past forecasts compared with the usual level (with the number of forecasts whose first month has ended and how many of them have been checked, the same count Track record gives), and how the list changed since the previous report: which forecasts are new on it, which stay and which left, by full country name. The full report described in Section 9 is one click away.
- **Latest run** (under How it works) shows the latest run's coverage, models, costs and health, an impact map and a risk table. It shows when the data was last updated and warns when the data service is behind the latest release.
- **Countries** lists every country with its latest scan and the date of its latest forecast run; only the forecasts a run published count, never a reference or a forecast rebuilt later for testing. A country's page gives an outlook per forecast (how far above or below its usual level, whether it is forecast to worsen, stay level or ease, the expected peak, and which recent reports flagged it), the report's evidence, impacts and decision point for any flagged forecast, and every question for the country, filtered by hazard (only hazards the country has questions for are offered). Each question has one hazard name everywhere: hunger for food crisis questions, drought for drought alerts. A yes-or-no alert has no expected peak.
- **Scan and break check** (under How it works) shows the horizon scan's scores, tiers and regime-change judgements.
- **All forecasts** lists every question one run answered, with a picker for earlier runs or for all runs (each question at its latest forecast). A map shows one measure at a time, as a multiple of the usual level, as a number or per 1,000 people, and a click lists that country's forecasts. It is sorted by default by how many people a forecast puts above the usual level, the report's own ordering. The table gives the expected figure in the peak month, the multiple of the usual level (marked when the usual level is near zero, since a multiple of almost nothing is large by construction), the change since the previous run and the track; for a past run it also says whether each forecast did better than, close to or worse than the usual level, a column never shown for the latest run because its months have not happened. The filters sit in the address, so a view can be shared, and the list downloads as a spreadsheet.
- **Each forecast page** opens with the answer in words, using the same chance words as the monthly report ("very likely 15 million or more each month"), the expected figure in the peak month and the multiple of the usual level, then bars for the chance of each outcome, month by month, with the full calculation one click away. The figures are the same pooled forecast the home page, the report and the map show: the simple average of the models (the anchored blend for conflict deaths), with the other pooled forecasts kept in the detail view. Below come the reasons, with one plain summary and each model's own reasoning under its name in a folded list, the evidence the scan drew on and what would change the forecast, then four steps: the scan, the break check, the forecast and the check against outcomes. Each step's prompts and responses load only when a reader opens them. A side column gives the details, earlier forecasts of the same question and downloads for researchers.
- **Data sources** (under How it works) lets a reader browse each data source, grouped by category (resolution data, conflict forecasts, weather and climate, situation reports, other alerts). Each source shows when it was last updated and how many rows it holds, and expands into its data, filtered by the country chosen at the top.
- **Deep research** (under How it works) shows Sibyl, described in Section 6.
- **Costs** (under How it works) shows spending by run, stage and model, and compares Fred's own records with what each provider billed (Google publishes no bill Fred can read).
- **Track record** opens with "How good are Fred's forecasts?": one generated sentence saying where Fred beats the country's usual level and where it trails, a report card with a verdict for each kind of forecast (Better, About the same, Worse, Worse and improving, or Too early below 30 checked questions; the line between them is 5% less or more error than the usual level), two charts of error by the month the forecast was made (counts and yes-or-no alerts, with the history-based reference and the usual level beside Fred), the average error so far, and the latest report's best and worst calls, each labelled with the six months it covered. Below, "For researchers" holds tabs by run (newest first, with a link to each run's pipeline review), by model, by hazard, benchmarks, deep research, coverage and the analysis reports. On the whole dashboard, as in the pipeline, "Fred's forecast" is the simple average of the ensemble members, which scores better overall than the weighted blend; the weighted blend stays in the researcher tabs. The home page's track-record card lists the same verdicts as the report card on Track record. Current models are marked "Active", a new model shows as "awaiting first scores", and retired and shadow models sit behind a switch. Counts and yes-or-no scores are never averaged together.
- **Analysis reports** (a tab of Track record) lists the written reviews by month: after each scoring round, a skill analysis and a review of how outcomes were graded; after each forecast run, a review of the pipeline with a verdict. Each can be read on the page or downloaded.
- **Downloads** (under How it works) offers forecasts, scores and model rationales as files: per-question score files for each ensemble with the full six-month forecast, a per-model summary, and the written explanation each model gave, filterable by hazard. Every export says which rows are test data.
- **Experiments** (under How it works) lists every test in the experiments register: what it compares, which forecasts it covers, and when and how it will be judged. Finished tests are behind a switch.
- **How it works** explains Fred in plain words: the monthly cycle, how one forecast is made, what is forecast and what checks it, and what Fred cannot see yet, the last three read from this document so the page and the document agree. It links to the system pages, the eight slide decks, this document with all its earlier versions, and the AI prompts with theirs. Old addresses of these pages redirect to their new ones.

A switch on the Latest run page shows test data; it is off by default (Section 11).

## 11. Operations

### Schedule

| Job | When (UTC) | What it does |
| --- | --- | --- |
| CrisisWatch check | Daily 06:17, 1st to 12th | Asks the Internet Archive for a fresh copy of CrisisWatch and reads it |
| Drought water-balance feed | 8th, 05:40 | Rebuilds the SPEI-3 country figures from Copernicus data |
| Monthly refresh | 11th, 03:00 | Refreshes every source, runs the resolution machine, then grades, scores, recalibrates and publishes |
| Regime-change recall check | 12th, 04:37 | Scores both regime-change readers against real breaks |
| Forecast pipeline | 13th, 00:00 | Scan, questions, forecasts, Sibyl, report, publish |
| Batch watcher | Every 2 hours, 13th to 17th | Backstop that starts the next forecast stage when batches finish |
| Weekly refresh | Sundays, 03:00 (not 10th to 13th) | Conflict forecasts, GDACS, ReliefWeb, ACLED political events, GDELT, CrisisWatch |
| Hazard history | Nightly 20:30 (not 10th to 12th) | Extends the resolution machine's history and base rates |
| Database compaction | 4th and 20th, 04:17 | Reclaims space in the working database |
| Billing reconciliation | 1st, 05:47 | Compares recorded spending with Anthropic's and OpenAI's bills |
| Drive archive | Mondays, 05:23 | Copies any finished cycle not yet archived to Google Drive |
| Analysis report sync | Daily 09:41 | Copies the written reviews from Drive to the public download area |
| Watchdog | Daily 11:00 | Fails loudly if any job above has not succeeded within its expected interval, or if the dashboard serves stale data |

Scheduled jobs on GitHub often start hours late, which is why the monthly refresh runs two days before the forecast and the watchdog exists.

### The forecast pipeline

The forecast runs in four stages. The first scans countries and sends the regime-change requests as a batch; the second collects them and sends triage; the third collects triage, creates questions and sends the forecasts; the fourth collects the forecasts and finishes. A watcher, started by each stage, checks the batches every few minutes and starts the next stage when they are done. If a provider refuses a batch, Fred retries over a fixed budget of minutes, then re-batches at collection and waits up to an hour and a half before asking one by one at full price. A slow batch is given up to a day. Before any spending, every provider is asked whether it will answer; one that refuses is left out of the run.

### Cost tracking

**One monthly cycle has a budget of 100 dollars**, with a warning at 80. A cycle runs from the data refresh on the 11th to the last published report. Grading, the scan, the ensemble, the two reports and Sibyl's control questions always run; the ensemble is never cut to save money. Everything else asks first, and if the month would pass 100 the extras go in a fixed order: second readers, Sibyl's critic, prompt tests, scenarios, and last the questions Sibyl picked, those with the weakest sign of change first. A test that loses its run for want of money is recorded as "not run, budget". Backfills and other one-off work are counted apart. If the check itself fails, the forecast goes ahead.

Every model call and web search is logged with its tokens, price and stage, at the batch or cached rate where one applies. Prices that end on a date carry the date and the price after it. The Costs page and the run's health report count the same calls, so their totals agree. On the 1st of each month Fred compares its own totals with the bills Anthropic and OpenAI report and shows any difference above 15% in red.

### The database

Every stage reads and writes one working database, which travels between jobs. Only one job may change it at a time. Before saving, each job checks that nobody saved a newer copy while it worked, and stops rather than overwrite it; a job started by another first checks that its trigger actually produced a database. Every job checks there is room for the database before opening it and records how much it added. Each saved database must contain the tables it should, or it is not treated as the real one. Compaction twice a month keeps it from growing without bound.

### Diagnostics and archive

Each run keeps a record: every model call, its cost and its result; the reasons questions were included or skipped; and a list of anomalies, worst first. A debug bundle is built at the end of each forecast run. It opens with that list of anomalies and holds the triage summaries, every model call, the batch and cost records, connector freshness, each model's completeness, a comparison with the previous two runs, and the workflow logs. The monthly refresh builds a similar bundle for its data: which address each source was asked, what it answered, why each graded cell got no figure, and every table's row count and freshness. The publish step gathers the whole cycle's diagnostics into one file. Credentials are scanned for and removed before any of these is written. Every finished cycle is copied permanently to Google Drive with a compressed copy of the database. A register of known faults reports each problem once, with its cost, its owner and how long it has been present.

### Security and the public copy

Fred publishes a copy of its database for the dashboard. Before upload, every text column is scanned and cleaned of anything that looks like a password or key; the upload stops if anything survives. The copy leaves out data Fred may not republish (raw ACLED events, EM-DAT figures, ACAPS's analytical products and the pages Sibyl read), though the monthly totals derived from them are kept. Keys never travel inside web addresses. The data service limits how fast any one visitor can ask, caps the size of any answer, and does not publish a map of its internals. Links written by a model are shown as links only if they are ordinary web addresses. The dashboard's data service checks the release every minute and switches to a new database on its own, refusing a download that is incomplete or does not match the published fingerprint. Its status reports the database it actually serves; a check after every publish, and again daily, compares that with the release and fails loudly when they differ. Until the service catches up, the dashboard shows a banner rather than silently showing old data.

### Model configuration

Every model is named once in a central configuration, with its price per million tokens kept separately. Each model's thinking effort is set explicitly rather than left to the provider's default, which can change between versions. The ensemble and every task (triage, regime change, Track 2, scenarios, search fallbacks, the report) refer to those names, so swapping a model is a one-line change plus its price.

### Test mode

A run in test mode is identical to a real one, except that everything it writes is marked as test data. The dashboard hides test data unless the menu switch is on, which also shows an amber banner. Test data never reaches calibration, scoring or advice, a test run never changes a real question, and Sibyl's research is skipped on test runs unless deliberately enabled. A run started by mistake without test mode can be marked as test data afterwards.

## 12. Switched off or retired

- **Silenced hazards.** Displacement inflows, civil unrest, heatwaves and the old armed-conflict code are blocked at every stage, because no reliable source can grade them. Two further codes (epidemics and economic crisis) were never switched on.
- **Hazard tail packs**, a third round of searches for flagged hazards, were retired because the counter-evidence check and the scan's own evidence already covered the same ground.
- **The question-level research pipeline**, in which a model wrote a research brief for each question, was replaced by the structured feeds, which are reproducible.
- **Prediction markets** (Metaculus, Polymarket, Manifold) are switched off in production because their services refuse or time out. The system's own default would switch them on, so any new job must keep them off explicitly.
- **Model self-search**, in which a forecasting model could ask for one extra web search, is off. It needs three settings together, so a prompt can never offer a search the system would refuse.
- **People-affected questions for drought** are not asked; drought is forecast as food crisis.
- **EM-DAT** is not read, for want of an account (Section 2).

## 13. Practical guidance for forecasters

Fred supports human judgement rather than replacing it. A good way to use it:

1. Start with the horizon scan and the regime-change flags.
2. Read the structured feeds and the web evidence gathered for flagged hazards.
3. Read the counter-evidence to see the case against the flag.
4. Decide what would move the distribution, and by how much.
5. Make sure the forecast holds both the usual outcome and the plausible tail.
6. Write explanations that someone could later prove wrong.

## Changes in this Version

This section summarises the changes from July to December 2026, the period in which the system took its current shape. Every earlier version of this document can be read in full from the version selector above.

### December 2026

- **Two trials end by a written rule.** From 11 February 2027, once twenty questions have scores, Sibyl keeps whichever of its two trials has done better, with Fred's stored data in view or without, and publishes that one alone. The second reader of the scan stops after its two months, December and January.
- **Large standing crises are always asked about.** From the February 2027 run, fixed rules on recorded figures add the food, conflict, flood and cyclone questions the scan leaves out: 17 of the 32 scanned countries with a million or more people in food crisis had no food question in December. A monthly scorecard shows which large crises were missed.
- **A budget for each month.** From the 11 January 2027 refresh one full cycle is held under 100 dollars, with extras dropped in a fixed order and the ensemble never touched. The Costs page shows the month against its budget.
- **Cheaper reports.** The account of how Fred did is written once a cycle, from a summary a quarter the size, and a wrong country name now costs a corrected sentence rather than a second report.
- **A rewritten prompt for conflict deaths.** From the 13 January 2027 run the ensemble gets the rewritten conflict prompt; on past questions it cut one model's error by about a fifth, and still did not beat the reference. Claude Opus 5.5 keeps answering the old prompt too, so the change is judged live. More prompt lanes run on the ensemble track again, within 8 dollars a run.
- **The models carry at least a quarter of every published blend.** Conflict-death and food-crisis figures start from a historical reference; from the 13 January 2027 run the models hold a minimum share whatever their record, because Fred exists to use them. What that costs is scored every month, and the report says where the minimum applied.
- **Four models, not five.** GPT-6 Luna leaves the ensemble: leaving out its family improved the average on past questions. It keeps small jobs elsewhere, and past runs still show five.
- **Hazards compete on one scale.** The report's two lists are ranked by how many times the action size a forecast sits above its usual level, rather than by raw people, so the December list is no longer all hunger. The home page adds Fred's top forecast for each hazard.
- **The simple average is the published forecast.** From 15 December 2026 every page, report and package leads with the average of the ensemble members rather than the Bayesian pooling, because it scores better overall. Forecasts already published keep the pooling they were published under.
- **One set of verdicts.** The home page's track-record card now shows the report card from Track record, so the two pages can no longer disagree. The report states every figure against the country's usual level, never as a rise since last month.
- **Escalation signals judged, group by group.** On the recent years and the longer history, no group beats the reference distribution or earns a shadow trial. Drought and food stress, conflictforecast.org's history and the ReliefWeb reports are dropped; ACLED detail, neighbours' violence and CrisisWatch's history stay on watch. Nothing reaches a forecast.
- **How it works replaces the About page.** It explains Fred in plain words and holds the system pages, which have moved under it with plainer names; the More menu is gone, the test-data switch is on Latest run, and a new Experiments page lists every test Fred runs on itself. Old addresses redirect.
- **Three tests made fairer.** The estimate of the month in progress is chosen on all months, not only on months that moved, and the simpler method now wins. The early reports of fighting are retested on every country ACLED covers, chosen without knowing the outcome. A capped hindcast drops whole questions at random rather than the newest ones.
- **Prompt lanes are judged against what Fred publishes.** A lane runs on a track only if, on past questions, it was not clearly worse than the published reference over all months and on the months that moved.
- **Drought, cyclone and food-crisis forecasts gain a statistical reference.** Each is scored, and pooled with the models in an unpublished anchored forecast from the 13 December run. Food crisis on the ensemble track switches from the 13 January 2027 run, having beaten the published forecast on past runs read as each forecast date stood.
- **Track 1 conflict: the models' weight may reach zero.** The weight is now pulled toward none on Track 1, where the models had added nothing to the reference; leaving each month out, this did better on all months and on months that moved. From the 13 December run.
- **Drought alerts arrive late; Fred now says so.** GDACS publishes many drought alerts months after the month they cover, which hid alerts from most of November's worst drought misses. Recent drought months are marked provisional in prompts and graded after 120 days, and the drought reference uses only what was known on the forecast date.
- **Cyclone events keep the models' forecast.** The rule now asks a reference only to be no worse than climatology, and the cyclone reference passed it. The owner turned the switch down before it took effect, since no model would have had a part in the figure; the two are watched side by side.
- **The GDACS history is checked on every path.** Each run checks the alert history it sent, on both tracks and in Sibyl's pack, month by month and across countries. On the 13 November run the only fault was a repeated month in one list, fixed in November.
- **Four more conflict prompt lanes.** One shows the country's count history and its closest past months, one shows each model its own record, and two ask only how the count will move, from evidence after the last counted month. All run beside the published forecast and change nothing in it.
- **Signals that may come before the count.** Reports of fighting from OCHA and IOM, fires where fighting has been, and local-language news are now stored and tested against the months that moved. None reaches a forecast.
- **A longer conflict history for testing, and a tested nowcast.** Escalation tests can now read ACLED back to each region's first year. The estimate of the month in progress is scored each month on past months, and the better of two methods is used.
- **One scorecard for every conflict-death forecast.** Every source is now scored on the same months, split by whether the count stayed, moved or rose sharply, with the sample each verdict still needs. Rare onsets and escalations are listed one by one.
- **Conflict-death forecasts now start from the country's own record.** From the 13 December run the published figure is the anchored forecast, on both tracks, with the models' weight fitted each month. It beat the ensemble forecast on past runs. The report says how much weight the models carry.
- **No counter-evidence searches for conflict.** The flag that triggers them has not told rises from falls in conflict deaths.
- **Uncertainty routing for conflict questions from the 13 January 2027 run.** Ranking by where the reference distribution is least sure caught more of the months that moved than the flag. A date in the settings switches it, so nobody has to remember.
- **Onset and major escalation are defined and counted.** Every signal was scored against them; none beats the reference distribution's own probability, and the flag, outside forecasts and CrisisWatch cannot yet be judged.
- **"Unusual" is judged within each hazard.** The report's test compared every forecast of a month with all the others, so changing the conflict figures moved four flood tags. The watchlist is now capped per hazard too.
- **CrisisWatch history is recovered weekly until complete.** The archive refused the first five-year walk; the recovery now waits, stops when refused, and resumes where it stopped.
- **New escalation signals, stored and scored.** ACLED event detail since 2018, neighbours' violence, conflictforecast.org's past forecasts, scheduled triggers and drought or food stress are now monthly features, scored against onset and major escalation. None adds anything worth acting on; none reaches a forecast.
- **An escalation screen, in shadow.** A calibrated chance of onset or major escalation for every country each month, a checklist read from CrisisWatch, and two models' reading of the top twelve are stored and scored. The screen does not yet beat the reference distribution, so its uses stay off.
- **A critic for Sibyl, unpublished, from January 2027.** A GPT-6.1 Sol critic challenges each Sibyl forecast for up to two rounds and Sibyl revises or keeps it; the result is scored, never published. A cross-family critic won a large forecasting contest in 2026, while single-model self-critique has shown nothing.
- **The longer conflict history checked, and two weight tests.** The history read from ACLED's events matches Fred's own series closely and adds training years, not test events: 14 onsets and 19 escalations from 2020. Reports of fighting from OCHA and IOM, now tested on ten years rather than eleven months, caught more onsets than the reference distribution, but only among countries chosen knowing they later had fighting, so they are retested before any use. A model weight that grows when a forecast departs from the reference did no better than a fixed weight and runs in shadow.
- **Plain page names and a visible menu.** The dashboard's pages now have plain names in a top bar, a strip on every page saying the forecasts are experimental, and tooltips that explain each term plainly and then technically. The first of five redesign steps.
- **The home page is now this month's forecast.** It leads with the forecasts that need attention, each with its decision point, and says the decision is due now when its month has passed; the report had printed past months as deadlines. Country pages now open with an outlook per forecast.
- **Track record, one page for everyone.** The scores and the written reviews now share one page that first answers how good Fred's forecasts are, in plain words, with a verdict per kind of forecast; the detail sits in tabs for researchers. The dashboard now shows the simple model average as Fred's forecast, as it scores better than the weighted blend.
- **All forecasts and the forecast page, rebuilt.** All forecasts shows one run at a time with a map, plain filters and, for past runs, how each forecast did against the usual level. A forecast page now opens with the answer in words, then the reasons and the steps that made it.
- **Dashboard review fixes.** Every page shows the same pooled forecast and the same counts of forecasts made and checked. Tables scroll on phones, pages carry their own titles, the report and country pages state the gap from the usual level as such, past decisions read "overdue since", and question pages fold each model's reasoning under its name.
- **Ready for first-time visitors.** The home page now says in one line what Fred is, titles itself by the six months forecast and counts what the run did. Shared links show a preview card, the site has its own icon, and a missing or failing page says so in plain words.
- **Corrections for each model's lean no longer touch a forecast.** From the 13 January 2027 run they are worked out and scored but not used. On countries and months held out of the fitting none kept a gain, and two made forecasts worse; in December they had raised the average drought alert chance by about ten points.

### November 2026

- **Conflict forecasting, before the December run.** Replayed on past runs, the anchored forecast beat the published one on both tracks but not the reference pool alone. A version on the newer pool now runs beside it, comparisons are split by months that moved, and which pooled forecast is shown is set in one place. Nothing published changes.
- **Months known only as a floor are scored as a floor.** A conflict displacement month graded on a DTM rise, and a flood or cyclone month graded on an IDMC displacement count, are now judged only on whether the forecast expected at least that many, under scores of their own that never feed the model weights or advice. They had been scored as the exact answer, which rewarded forecasts that bet on the floor.
- **About page restructured.** This document now opens with a short summary, describes the system as it is now, and keeps the change log at the end. Several statements were corrected against the code, and the page no longer loads every archived version at once.
- **More conflict displacement figures kept.** ReliefWeb reports are now read for every listed conflict country, up to fifteen a month, most relevant first. A figure about another month is credited to that month, and a blank "new or running total" answer is read again rather than discarded.
- **A monthly report shows where displacement figures are lost.** Before any rule is loosened, Fred measures each step from report to accepted figure, with examples of every rejection.
- **A second regime-change reader, for comparison only.** GPT-6.1 Sol now receives the same regime-change prompt as Gemini 3.8 Flash. Its answers never change anything; a monthly check on the 12th scores both against real breaks.
- **December model line-up.** GPT-6.1 Sol, Gemini 4 Argon and Gemini 3.8 Flash replace GPT-6 Sol, Gemini 3.1 Pro and Gemini 3.6 Flash. Each inherits its predecessor's record. Gemini 4 Argon is a new generation, and its settings are now sent correctly.
- **Performance Analysis page.** The written skill, grading and pipeline reviews are published by month, readable on the page or as PDF and Markdown.
- **Slide decks on the About page.** Eight decks explain Fred part by part, and a check reminds contributors to update them when the system changes.
- **Counter-evidence experiment.** From the December run, half of eligible questions are forecast without the counter-evidence check, because models that cited it moved away from the outcome more often than toward it.
- **Dashboard outage fixed.** For about five days the dashboard could not read its data, written by a newer database library. Every install is now held to a compatible version, and an unreadable file is refused.
- **ReliefWeb figures dated by their own words.** A figure about an earlier event or another hazard no longer grades a month, and a stated count of people beats a household conversion.
- **Floods and cyclones give no answer for a month in progress**, as drought already did.
- **Performance page.** All three scores beside the toughest benchmark, a monthly trend, and a skill bar for each model; new models show as "awaiting first scores".
- **Displacement admission recorded.** Each run records which source made a country eligible for displacement questions, and a newly counted source is held out of learning until six of its months have resolved.
- **Conflict forecasting, five more prompt lanes.** A move judged against the starting distribution, evidence sorted by date, measured hit rates, numbers or text alone, and a shorter method are each tested on past questions and then, if they hold up, live beside the rewritten prompt. Fred chooses which run every month; nothing published changes.
- **Conflict forecasting, statistics on stored data.** A second reference pool built partly on death counts beat the first over five years of history. A correction around each model's starting distribution is scored on the side. Regime-change flags, CrisisWatch tags and outside forecasts are now counted for what they have been worth; none has yet shown a clear effect.
- **Conflict forecasting, first steps.** Every layer above the reference distribution had made conflict-death forecasts worse. From December an anchored forecast and two rewritten prompts are scored beside the ensemble, an experiments register tracks every test, and a hindcast tries prompts on past questions. Nothing published changes.

### October 2026

- **Monthly cycle moved to the 11th and 13th**, from the 28th and 1st, so the forecast sees a complete month of ACLED data, the new CrisisWatch edition and the new rainfall outlook.
- **Provider pre-flight.** Each run asks every AI provider whether it will answer before spending anything. A provider at its spending limit is left out, and Sibyl and the report do not start without Claude.
- **Billing reconciliation.** On the 1st, Fred compares its recorded costs with Anthropic's and OpenAI's bills; the Costs page shows both.
- **Sibyl's cost cut by three quarters.** Each research step now carries a compact record of earlier steps. Sibyl takes 15 questions with two trials each, a reconciler when they disagree, and a $25 cap.
- **Cheaper prompt caching.** Claude's reusable prompt section now ends where the shared text ends, so far more is read back at the cached price.
- **Fewer wasted web searches.** The scan stops searching once a source pack is full.
- **Flood and cyclone questions graded by the resolution machine.** They were graded only where IFRC published a matching report; now 47 of 66 flood months and 24 of 33 cyclone months due in October had grades.
- **Conflict displacement graded on a ladder.** IDMC first, then OCHA or UN figures from ReliefWeb, then IOM's rise in displaced people as a floor; tenfold disagreements are flagged.
- **Conflict displacement asked only where reported regularly.** Other countries cost model calls for forecasts that could never be marked.
- **Conflict displacement fixed at the source.** IDMC figures for every cause had been summed, so typhoon evacuations read as conflict. Fred now keeps only conflict, IDMC's recommended figures, and settles a month only after 90 days.
- **Food-crisis questions only where figures are current**, within nine months; the IPC is read for a FEWS NET country once FEWS NET stops publishing.
- **FEWS NET ranges shown in full**, with the question graded on the lower end.
- **Rainfall outlooks as chances.** The prompts show the chance of a dry and a wet month beside one in three, not a fixed millimetre cut-off.
- **Regime-change wording experiment.** Half of full-ensemble questions are told to move their forecast in the flagged direction rather than widen it.
- **Shared advice as observations.** Advice no longer gives orders, no longer contradicts the starting distribution, and is never borrowed from another hazard.
- **The latest forecast counts.** When a window is forecast twice, the latest production forecast is used everywhere, and test runs never count.
- **Test runs forecast every question they ask**, without touching real questions.
- **Sibyl reads the grading source first**, and its first trial is shown Fred's structured data while the second is not.
- **Sibyl's alternatives, failure labels and second model.** Rearrangements of its trials are scored at no cost; post-mortems name the kind of mistake; a GPT trial is scored on the side, never published.
- **Sibyl forecasts need evidence.** A forecast whose trials never completed a search is not published, and July's evidence-free forecasts are left out of Sibyl's record.
- **CrisisWatch said aloud.** Every conflict prompt names the newest edition and whether the country is listed; Palestine is counted under "Israel/Palestine".
- **Five prompt blocks corrected**: rainfall stored in the right unit, displacement flows never negative, INFORM severity on its 0 to 10 scale, food-crisis history counted honestly, and one base-rate block per prompt.
- **The report compares itself with the right month**, and reports that fail validation are marked UNVALIDATED.
- **The dashboard picks up new data on its own** and warns when it is behind.
- **Security before going public.** The public copy is scanned for keys and leaves out data Fred may not republish; the data service limits visitors; Sibyl opens only public pages; the report PDF cannot pull in files.
- **Database kept in check.** Re-checks of frozen answers write a line only when something differs, and compaction runs twice a month.

### September 2026

- **Conflict-death base rate as a distribution.** Each conflict-death prompt shows a starting distribution and tells the models to copy it; "last month" is always a complete month.
- **Advice follows model upgrades** and half of questions get none, so its effect can be measured.
- **New models earn their weight.** A new version starts from its predecessor's record, retired versions drop out, and candidate models can run as shadows.
- **"Same as last month" benchmark** added; summaries count each question once; revised outcomes are kept.
- **Conflict deaths graded on all event types**, the series they are forecast from, rather than battles alone.
- **Drought-alert history counted in calendar months**, and each ensemble member's yes/no answer is stored and scored.
- **ENSO computed from the index** rather than read from a web page, after a strong El Niño was recorded as neutral.
- **Drought grading no longer depends on one feed**, needs two indicators for a zero, and gained the SPEI-3 water-balance feed reaching back to 2016.
- **Resolution machine fixes**: no ceiling of zero, a three-fold allowance over GDACS exposure, no GDACS ceiling for floods, cached sources used when a source is down, and the history replayed newest first.
- **Silence sweep scoped.** A ReliefWeb report naming a country no longer counts as a disaster there; only its main country counts.
- **Batch path rides out outages.** Refused batches are retried and re-batched before falling back to full price.
- **Model upgrades**: Claude Opus 5.5, GPT-6 Sol and GPT-6 Luna, with thinking effort set explicitly.
- **The report's worsening test rebuilt** to ask whether the planning figure moved, not only whether the burden is large.

### August 2026

- **Resolution machine runs on a schedule.** It grades the last three months on each monthly refresh and replays history nightly, with its spending on the Costs page.
- **The machine tells the models how they will be graded**, generated from its rulebook.
- **The monthly report** launched and was rebuilt: entries ordered by extra people expected, a decision and deadline for each, a second-reader section, and a sector comparison.
- **Core data refreshed before the forecast**, not two weeks after it.
- **Public release kept under the size limit** by leaving out the machine's working tables.
- **Staged batch pipeline in production**, at half the model price with identical forecasts.

### July 2026

- **Sibyl launched**, an independent forecaster researching the open web.
- **Resolution machine built** for cyclones, floods and drought.
- **Model line-up renewed** and three providers retired; thinking settings now take effect.
- **Zero bands and a 1,000+ fatality band** added to every banded measure.
- **Forecasts cover exactly the months each question asks about.**
- **Scores use the standard textbook formula**, and months with no data are no longer scored as "nothing happened".
- **Past accuracy feeds back into the ensemble** through calibration weights.
- **Regime change and triage run one pass**, since a second identical pass added nothing.
- **Counter-evidence reaches the forecasters at level 1**, where it had been generated and never shown.
- **Hazard tail packs retired.**
