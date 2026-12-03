# Exploratory tower-base fatigue sensitivity

The response is the stationary fore-aft Dirlik moment-range damage-equivalent load at one reference cycle per second, using an illustrative Wöhler exponent of 4. Lifetime fatigue additionally requires a structural detail and stress conversion, an S–N curve, and joint operating and parked sea-state occurrence weights.

Use the specified bounds of 4–25 m/s for mean hub-height wind speed, 4–10 m for significant wave height and 7–16 s for peak period. Independence and uniform densities are study assumptions. The input law represents the specified rectangular domain, without site-level joint occurrence weights. The RAFT case uses the flexible VolturnUS-S tower with aligned IEC IIB turbulent wind and JONSWAP seas. See the parent case documentation for model assumptions.

Fit a log-response Kriging surrogate with maximum posterior variance acquisition and an independent RAFT holdout. Compare successive Sobol checkpoints and the built-in and SALib estimates on the same surrogate. There is no direct simulator Sobol reference in this run.
