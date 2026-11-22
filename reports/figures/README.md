# Part 4 figures

Written by `python scripts/plot_topics.py` from `reports/part4_topics.json` and `reports/part4_validation_chatgpt.json`; do not edit by hand. The figures hold aggregates only, no usernames. Each comes as PNG (2000×1125, for slides) and SVG.

- **Web and career questions lead; almost a quarter match no topic** [`part4_sizes.png`](part4_sizes.png) · [svg](part4_sizes.svg). Share of questions per keyword topic; blue marks the topics that rely on few answerers.
- **Four topics rely on their top 10 answerers more than chance predicts** [`part4_reliance.png`](part4_reliance.png) · [svg](part4_reliance.svg). Headline. The band runs from the random draw's mean to its 95th percentile, which is the threshold; it is not a full interval. Blue = above the band in every quarter (rule set after seeing the data; with the planned ≥50% rule, 9 of 12 qualify). Other (no keyword match) meets the rule but mixes topics, so it is grey.
- **Most topics gained answerers; Python fell 8%, C# stayed flat** [`part4_answerers.png`](part4_answerers.png) · [svg](part4_answerers.svg). Each panel has its own scale. ×ratio is the mean of the last 4 quarters over the first 4; within 3% of 1 counts as flat. Data and ML grew most (×1.94).
- **Data and ML questions go unanswered most often** [`part4_unanswered.png`](part4_unanswered.png) · [svg](part4_unanswered.svg). Dots exclude questions whose body was removed; the rule marks the rate over all questions.
- **Top answerers rarely leave, yet 25–43% of answers come from people who do** [`part4_fragility.png`](part4_fragility.png) · [svg](part4_fragility.svg). Grey: share of the top 10 answerers who left; orange: share of answers written by people who left. Means, because every median top-10 inactive rate is 0.
- **The 11 keyword topics agree with ChatGPT on 52–88% of sampled questions** [`part4_validation.png`](part4_validation.png) · [svg](part4_validation.svg). Appendix. Human check (53 questions): accuracy 0.62, κ 0.65 vs keywords; agrees with ChatGPT on 62%. Below 0.6, so weaker evidence: C# and .NET; Python; C, C++ and systems; Mobile and game development; Web development.

Source: 221,796 questions and 700,601 direct answers.
