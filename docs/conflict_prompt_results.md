# The rewritten conflict prompt on Track 1

Owner decision of 29 December 2026 (prompt 14, Stage A, Parts 5 and 6). From the 13 January 2027 run
every Track 1 member is sent the `ace_v2b` prompt on conflict deaths. RPS, lower is better.

## What was known when it was chosen

The hindcast pinned in `pythia/data/hindcast_pinned/` asked Claude Opus 5.5 the old prompt and the new
one on the same past Track 1 questions (62 questions, 117 question-months, 90% intervals from resampling
questions).

| Track 1 | RPS | against the old prompt | against `ref_pool_v2` |
|---|---|---|---|
| Old prompt | 0.0547 | | +0.0133 [+0.0069, +0.0194] |
| New prompt (`ace_v2b`) | 0.0428 | -0.0119 [-0.0173, -0.0070], 22% lower | +0.0013 [-0.0017, +0.0041] |
| `ref_pool_v2` alone | 0.0414 | | |

So the new prompt is clearly better than the old one, and brings the member level with the reference. It
does not beat the reference. On the months that left their band the two prompts cannot be told apart
(-0.0037 [-0.0168, +0.0087]). This is one model, asked today about the past. The other three members have
never been tried on it.

The live lane has run once, on the 14 Track 1 questions of 13 December 2026. None has resolved.

## How it is judged from here

`ace_v2b_live_t1` in the experiments register: the Claude member's production forecast minus its own
answer to the old prompt (lane `ace_legacy`) on the same question and month. It is judged at 60 paired
questions, or at 40 if the interval is clear of zero. If the new prompt is clearly worse, the proposal is
to set `PYTHIA_ACE_T1_PROMPT` back to `legacy`. At about 14 questions a month, 40 questions are sent by
the March run; they resolve month by month after that.

## Checks before the change

- **The December questions.** All 14 Track 1 conflict prompts of run `fc_1797159083` were rewritten from
  the text sent. Every replacement was found, for every question, and the result matches what the
  December `ace_v2b` lane was sent on all 14.
- **The lanes.** The 13 lane prompts built for those 14 questions (182 in all) are byte-identical before
  and after the change.
- **One difference.** Six of the 14 December questions sat in the half of the regime-change test that is told
  to move the forecast. From January the text under the rewrite carries no arm of that test, so a lane on
  such a question no longer holds that block either. Otherwise half the new prompts would carry an
  instruction the rewrite contradicts.

## What does not carry over

- **Recalibration.** No correction fitted under the old prompt is applied to the new one. In December the
  corrections were applied on 8 of the 14 questions and held in shadow on 6; in January they are held in
  shadow on all. The new prompt earns its own once it has ten resolved questions.
- **Advice.** The findings on priors and on bands were measured under the old prompt, and are not shown
  beside the new one.
- **The regime-change wording test** loses these questions, about 14 a month.
- **The hindcast** keeps the old prompt as its `control`, read from what each run stored. A question whose
  old prompt was not stored is left out and counted.

## The lanes in January

Projected with December's question counts (14 on Track 1, 21 on Track 2) and December's call prices:
USD 6.15, of which 5.17 from the main budget of 8 and 0.98 from the 1.50 for lanes with no evidence.

| Track | Model | Lanes that run |
|---|---|---|
| 1 | Claude Opus 5.5 | `ace_legacy`, `ace_movecall`, `ace_dated`, `ace_hitrates`, `ace_short`, `ace_short_low`, `ace_count_history` |
| 2 | Gemini 3.8 Flash | `ace_v2a`, `ace_v2b`, `ace_movecall`, `ace_hitrates`, `ace_blind_numbers`, `ace_count_history`, `ace_track_record`, `ace_v3_plus` |

On Track 1 the gate keeps out `ace_v2a`, `ace_blind_numbers`, `ace_blind_text` and `ace_v3`, each clearly
worse than `ref_pool_v2` on past questions. `ace_v2b` does not run there because production asks it.
