# Exploratory tower-base bending sensitivity

The response is the larger absolute endpoint of RAFT's fore-aft mean ± 3σ moment envelope. The envelope represents a stationary operating sea state and has no specified return period or averaging duration.

Use the specified bounds of 4–25 m/s for mean hub-height wind speed, 4–10 m for significant wave height and 7–16 s for peak period. Independence and uniform densities are study assumptions. The input law represents the specified rectangular domain, without site-level joint occurrence weights. The RAFT case uses the flexible VolturnUS-S tower with aligned IEC IIB turbulent wind and JONSWAP seas. See the parent case documentation for model assumptions.

Fit a log-response Kriging surrogate with maximum posterior variance acquisition and an independent RAFT holdout. Compare successive Sobol checkpoints and the built-in and SALib estimates on the same surrogate. There is no direct simulator Sobol reference in this run.
