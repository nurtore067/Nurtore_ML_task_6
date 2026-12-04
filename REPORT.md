# Task 6 report

Student ID: 3242
Variant: 2 (3242 % 4 = 2)

Code: `solve.py` (run `python solve.py`; its printed output is saved in `run_output.txt`).

## Part A — Who will leave?

1. Columns used, and every column left out with its reason: used city, plan, contract, age, tenure_months, monthly_fee_tg, data_used_gb, support_calls_90d, late_payments_12m, outages_90d (all known at the snapshot date). Left out: **days_since_last_login**. It is counted up to the *export* date, and train was exported on 15 Sep, after the churners had already left (mean 55.9 days for churners vs 3.5 for stayers), while test was exported on the snapshot date. This is target leakage: CV gives 0.95 with it, but on the test file it carries no future information. Also left out **customer_id**, an identifier with no meaning.
2. My estimate of precision at 10 %, and how I got it: **≈ 0.55** (mean 0.548, std 0.03, range 0.49–0.60). I got it from 3 × repeated stratified 5-fold CV on churn_train, taking the share of churners among the top 10 % scores of each held-out fold. The base rate is 0.148. I trust it because the model (average rank of a random forest and gradient boosting) never sees the held-out fold, and the leaking column is removed, so train and test features mean the same thing.
3. One limit of my model: it is trained on customers from the 1 June snapshot (summer) and applied to the 1 September snapshot. If churn behaviour is seasonal or the company changed prices or plans, the patterns may shift, and the model cannot detect that because test labels do not exist yet.

## Part B — Customer types, and records to check

1. What I did to the columns before clustering, and why: dropped customer_id and **account_number**, which are identifiers (an account number has no numeric meaning and would create fake distances). I standardised the 5 usage columns (z-scores) because they are in very different units (tenge in thousands, GB, minutes, days), and without scaling spend and voice_min would dominate Euclidean distance.
2. How I chose the number of groups, and one line per group: KMeans for k = 2…8. **k = 4** has the highest silhouette (0.546 vs 0.43–0.48 for k = 3 and k = 5), a clear elbow in inertia, and KMeans and a Gaussian mixture agree on it (ARI 0.98).
   - 0 "travellers" (387): many roaming days (median 9), medium data (20 GB), most top-ups (6), spend ≈ 8.6k tg.
   - 1 "data users" (703): heavy data (median 41 GB), few voice minutes (153), spend ≈ 8.7k tg.
   - 2 "light / low-spend" (300): little data (4 GB) and voice (126 min), no roaming, spend ≈ 3.0k tg.
   - 3 "voice callers" (610): many voice minutes (median 893), little data (8 GB), spend ≈ 8.2k tg.
3. How I decided which records are suspicious: the bill should follow from usage. Inside each group I fitted a robust (Huber) regression of monthly_spend_tg on data, voice, roaming and top-ups, and measured each residual in robust z-units (residual / MAD). Exactly 40 records have |z| > 6 (6.6 to 17), and the next one is only 3.3, a clear gap. Most are charged far less than their usage implies, some far more. A generic IsolationForest finds only 3 of them, because their usage itself looks normal and only the spend is wrong.

## Part C — Support messages

1. My estimate of macro-F1, and how I got it: **≈ 0.83** (mean 0.833, std 0.02) from 3 × repeated stratified 5-fold CV on messages_train, using TF-IDF (words + bigrams) and logistic regression, **after removing the reference line**. With the line kept, CV gives 0.99, but that number is not real (see 2).
2. The words my model relies on most for each topic, and what that told me: billing: *payment, fee, price, refund, last month*; network: *signal keeps dropping, cannot reach any website*; device: *router, modem, sim, phone*; account: *registered twice by mistake, number, the app*. First, with the reference line kept, the strongest features were the desk codes (K4 → device, M2 → account, R7 → network, T9 → billing, 99 % match in train). In the test set the desks are spread evenly over predicted topics, so the system adds the code independently of content there, and a model built on it would fail. So I removed the line, and the model now uses real topic words. Second, many tickets contain distractor sentences from other topics ("I paid on time but got a late fee" inside a network ticket) or only generic text ("Something is wrong since the weekend"), and these cause most of the remaining errors.
