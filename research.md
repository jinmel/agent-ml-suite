# Five ML models for predicting Timeboost auction prices

**The most effective approach to predicting next-round winning bids in Arbitrum's Timeboost express lane auction combines regime-aware time series methods with game-theoretic behavioral models, not deep learning.** Given just 3 active bidders, strong price anchoring to previous rounds, and stochastic MEV-driven valuations, five fundamentally distinct model families each offer unique advantages. The optimal choice depends on whether you prioritize uncertainty quantification (Gaussian Processes), interpretable regime detection (Markov-Switching AR), latent value recovery (Kalman Filter), raw predictive accuracy (gradient boosting), or strategic realism (behavioral learning models). Empirical analysis of **151,000+ Timeboost auctions** from April–July 2025 shows extreme concentration—two entities won over 90% of rounds—with declining competition and bids anchoring heavily to prior outcomes, making this a tractable but strategically complex prediction problem.

---

## 1. Markov-Switching Autoregression captures anchoring and regime shifts natively

**Core idea.** The Hamilton (1989) MS-AR model posits that bid dynamics switch between discrete latent regimes—for example, a "calm" state where bids tightly track the previous round's price (high autoregressive coefficient φ ≈ 0.95) and a "volatile" state where MEV spikes break the anchor (lower φ, higher variance). The autoregressive structure directly models the anchoring behavior you observe, while regime switching captures the non-stationarity.

**Mathematical formulation.** For log-winning-bids:

> log(bid_t) = μ_{S_t} + φ_{S_t} · log(bid_{t-1}) + β_{S_t} · X_t + ε_t, where ε_t ~ N(0, σ²_{S_t})

The latent state S_t ∈ {1, 2} follows a Markov chain with transition matrix P. The Hamilton filter provides real-time regime probabilities ξ_{j,t} = P(S_t = j | data up to t), which are directly actionable.

**Feature integration.** Arbitrage profits and Binance volatility enter as exogenous regressors X_t with regime-dependent coefficients—capturing the intuition that arb profitability drives bids differently in calm versus volatile periods. A powerful extension uses **time-varying transition probabilities** (Filardo, 1994): large ETH price moves increase the probability of switching to the volatile regime, via logistic transition functions p_{ij,t} = logistic(x_{t-1}'γ_{ij}). Lagged bids from all 3 bidders enter as additional AR terms or observation dimensions. The recommended specification is **MSIH(2)-AR(1)**—switching intercept and heteroskedasticity with one autoregressive lag—which captures different bid levels AND volatilities across regimes while keeping AR dynamics stable.

**Key hyperparameters.** Number of regimes K (start with 2; test 3 via BIC). AR order p (start with 1; the anchoring story needs only one lag). Whether to switch intercept, AR coefficients, and/or variance (MSIH is the sweet spot). Estimation via MLE with EM initialization and multiple random starting values to avoid local optima. Implementation: Python `statsmodels.tsa.regime_switching.markov_autoregression`.

**Strengths.** This model excels at exactly what this problem demands: **autoregressive anchoring modeled via φ near 1**, regime-dependent volatility for calm versus spike periods, and interpretable regime probabilities. It handles non-stationarity without structural break tests. With K=2 and p=1, only ~10 parameters need estimation—feasible with a few days of data.

**Weaknesses.** Gaussian emissions may not capture heavy-tailed bid spikes. First-order Markov regime dynamics miss longer memory. Strategic interaction between specific bidders is not modeled. Multiple local optima in MLE require careful initialization.

**Academic precedents.** Hamilton (1989, *Econometrica*) is foundational. Krolzig (1997) provides the definitive MS-VAR monograph. Shachat & Swarthout (2012, *Marketing Science*) applied HMMs to model **bidding strategy switching** in auction experiments—the closest direct precedent—finding that bidders switch between constant-markup and strategic-best-response rules. Kim & Nelson (1999) combine regime switching with state-space methods, enabling a hybrid that bridges this model with Candidate #2. Cavicchioli (2025, *Journal of Forecasting*) provides recent optimal MS-VAR forecasting methodology.

---

## 2. Kalman Filter tracks a latent "true express lane value" from noisy bids

**Core idea.** A linear Gaussian state-space model posits a continuous latent state—the "true express lane value"—evolving over time, with each bidder's bid as a noisy observation of this value filtered through bidder-specific anchoring behavior. The Kalman filter optimally fuses the 3 bidders' noisy signals into a clean estimate and provides uncertainty bounds, updating recursively in real time.

**Mathematical formulation.** Define a 2-dimensional latent state x_t = [v_t, α_t]' where v_t is the true MEV value and α_t is the anchoring level (focal point):

> **State transition:** v_t = ρ_v · v_{t-1} + β_arb · arb_profit_t + β_price · ΔP_ETH,t + w_{v,t}  
> α_t = λ · α_{t-1} + (1−λ) · winning_bid_{t-1} + w_{α,t}

> **Observation model** (bidder i): bid_{i,t} = γ_i · v_t + (1−γ_i) · α_t + ε_{i,t}

This captures a crucial structural insight: each bidder's bid is a **weighted mixture** of their private value estimate (γ_i) and the prevailing anchor ((1−γ_i)). The parameter γ_i indexes how "informed" bidder i is—with only 3 bidders, these are individually estimable.

**Feature integration.** Arb profits and Binance price changes enter as exogenous drivers of the latent value v_t through the state equation. All 3 bidders' bids are the observations y_t ∈ ℝ³, with the observation matrix mapping the latent state to each bidder's bid with bidder-specific loadings. This is a **sensor fusion** analog—three noisy sensors measuring the same underlying quantity.

**Key hyperparameters.** State dimension k (start with 2: value + anchor). Process noise Q controls how fast latent value changes (small Q = smooth value; large Q = volatile). Observation noise R can be bidder-specific: R = diag(r₁², r₂², r₃²). The anchoring persistence λ (near 1 = very sticky focal point). All estimated jointly via MLE using prediction error decomposition. Implementation: Python `statsmodels` UnobservedComponents or `pykalman`.

**Strengths.** The **continuous latent state** naturally models the underlying MEV value that all bidders noisily estimate—the most physically meaningful representation. Kalman gain automatically balances prior belief versus new observation. With 3 bidders, each bid is a noisy signal of the same value, enabling true multi-sensor fusion. **Anchoring is modeled explicitly** through the α_t state. Real-time recursive updates require no re-estimation on full history. Very few parameters relative to data—excellent for sparse regimes.

**Weaknesses.** Linearity assumption (bids can't be negative—use log-transform). Gaussianity may miss heavy tails. Single-regime assumption cannot detect structural breaks without extension to Kim & Nelson (1999) switching SSM. No game-theoretic interaction between bidders. For nonlinear dynamics, requires Extended or Unscented Kalman Filter.

**Academic precedents.** Harvey (1989) and Durbin & Koopman (2012) are the standard references. Krasnokutskaya (2011, *Review of Economic Studies*) models auction-level unobserved heterogeneity as a latent multiplicative factor—the closest structural econometrics precedent. The Kim (1994) algorithm combines Kalman filtering with Markov switching, creating a powerful hybrid of Candidates #1 and #2. Shumway & Stoffer (1982) provide EM for SSM parameter estimation.

---

## 3. Gaussian Processes deliver calibrated uncertainty on sparse auction data

**Core idea.** A Gaussian Process defines a distribution over functions, providing both a point prediction and a calibrated uncertainty envelope for the next winning bid. GPs are the gold standard in small-data regimes: they work with as few as tens of data points, automatically calibrate complexity through the marginal likelihood (built-in Occam's razor), and encode domain knowledge via kernel choice. For a 3-bidder auction generating ~96 data points per day (at 15-minute intervals), GPs avoid the overfitting risks of more parametric approaches.

**Kernel design for Timeboost.** The composite kernel should capture four distinct aspects of bid dynamics:

- **Trend/anchoring component** (Matérn-5/2 with moderate lengthscale): captures the strong autocorrelation where adjacent rounds' bids are highly correlated—this IS the anchoring behavior
- **Periodic component** (ExpSineSquared × RBF): captures intraday MEV patterns—higher activity during US/Europe trading hours creates predictable bid cycles
- **Covariate kernel** (RBF with ARD on arb profit and volatility features): captures the relationship between market conditions and bid levels, with Automatic Relevance Determination learning which features matter
- **White noise kernel**: irreducible randomness from strategic bidding

The **Spectral Mixture kernel** (Wilson & Adams, 2013) is a powerful alternative that discovers frequency components directly from data without pre-specifying periodicity.

**Feature integration.** All features enter as input dimensions with individual ARD lengthscales. **Arb profit** directly represents express lane value—the GP learns its predictive weight automatically. **Binance volatility** (rolling standard deviation of returns) enters as a separate dimension. **Lagged bids** from all 3 bidders enter as a 3-dimensional input (or as sorted order statistics: highest, second, lowest). The GP posterior naturally produces prediction intervals: μ* ± 2σ* gives a ~95% prediction band.

**Key hyperparameters.** Kernel lengthscales (learned via marginal likelihood optimization). Signal variance per component (σ²_trend, σ²_periodic, σ²_arb). Noise variance σ²_n. Periodicity parameter p (expect 24h for daily cycles). All optimized by maximizing log-marginal-likelihood. Implementation: `GPy` or `scikit-learn.gaussian_process`.

**Strengths.** **No minimum sample size requirement**—valid predictions with as few as 5–10 data points, with uncertainty correctly widening when data is sparse. Posterior variance naturally widens during unprecedented market conditions. Kernel components are physically interpretable. No risk of overfitting with proper marginal likelihood optimization. Exact inference is tractable at this data scale (O(n³) is fine for n ~ hundreds to low thousands).

**Weaknesses.** Gaussian assumption gives symmetric prediction intervals, while bid distributions are likely right-skewed. Stationarity assumption in standard kernels may miss regime shifts. No mechanism for game-theoretic reasoning. Wrong kernel choice degrades performance—though marginal likelihood guides selection. Computationally scales as O(n³), though this is irrelevant at this data scale.

**Academic precedents.** Rasmussen & Williams (2006) is definitive. Wilson & Adams (2013, ICML) demonstrated spectral mixture kernels for time series extrapolation outperforming standard kernels. Frigola-Alcalde (2015) developed GP State-Space Models combining GP flexibility with state-space structure—a potential bridge to Candidate #2. Sarkka et al. (2016) proved equivalence between structural time series models and GP kernels. Wellman et al. (2012) applied self-confirming price prediction strategies in simultaneous auctions.

---

## 4. LightGBM on engineered lag features maximizes predictive accuracy

**Core idea.** Gradient boosted trees (XGBoost/LightGBM) operate as a powerful nonlinear function approximator over a carefully engineered feature space. While lacking the theoretical elegance of probabilistic or game-theoretic models, tree ensembles consistently dominate applied prediction benchmarks and provide SHAP-based interpretability. The key is comprehensive feature engineering that encodes temporal structure, market conditions, and bidder behavior into static features.

**Feature engineering strategy (6 feature families, ~80–120 features total):**

- **Lag features**: Winning bid at t−1 through t−20, first differences, percentage changes, and ratios to previous values. The t−1 lag will likely be the single most predictive feature given strong anchoring
- **Rolling statistics**: Mean, standard deviation, min, max, skewness, and coefficient of variation over windows of 4, 10, 20, 60, and 96 rounds. Exponential moving averages with spans of 5, 20, 60 rounds
- **Market volatility features**: Realized volatility from Binance ETH-USDT and BTC-USDT at 5-minute and 15-minute horizons, absolute return magnitudes, cross-pair correlation
- **Arbitrage profit features**: Rolling sums and means of arb profit, arb profit trends (short EMA minus long EMA), ratio of arb profit to winning bid (value capture efficiency), CexDex versus atomic arb split
- **Cross-features**: arb_profit × volatility (the key interaction—high vol plus high arb signals bid spikes), arb profit normalized by volatility
- **Bidder-specific features**: Each bidder's lag-1 and lag-2 bids, rolling aggressiveness (bid/winning price ratio), rolling win rates, inter-bidder spread and standard deviation
- **Temporal features**: Cyclical hour-of-day and day-of-week encodings, trading session indicators (US/Asia/Europe market hours)

**Key hyperparameters.** For LightGBM: learning_rate=0.05, num_leaves=31, min_data_in_leaf=20, feature_fraction=0.7, bagging_fraction=0.8, L1/L2 regularization. For XGBoost: max_depth=6, min_child_weight=10. Both with early stopping on a time-respecting validation set. Tune via Optuna with **TimeSeriesSplit** cross-validation—never shuffle, always respect temporal ordering, with optional 1–2 round embargo between train and test.

**Strengths.** Handles nonlinear relationships and feature interactions natively. Robust to feature scale and missing values. **SHAP values** provide per-prediction feature importance—critical for understanding what drives bid dynamics. Sub-millisecond inference time. Proven in the closest analogous domain: RTB advertising bid prediction (Wu et al., KDD 2015; Paliwal & Renov, DASFAA 2019). Can directly predict quantiles via quantile regression objective for risk-aware bidding.

**Weaknesses.** **Cannot extrapolate** beyond the training range—if bids enter unprecedented territory, predictions will be bounded by historical extremes. Requires substantial manual feature engineering (versus the automatic temporal modeling of Candidates #1–3). Batch retraining needed (though LightGBM's `init_model` warm-start enables semi-online updates). With ~1,400 rounds/day, the dataset is moderate—regularization is critical. No principled uncertainty quantification (quantile regression approximates this but less elegantly than GPs).

**Online/incremental variant.** LightGBM's `init_model` parameter enables continual learning: train an initial model on historical data, then periodically add new trees using recent batches. Streaming Gradient Boosted Trees (Gunasekara et al., 2024) use Hoeffding Trees as base learners for true online updates with drift detection. The practical recommendation is **batch retrain every 1–4 hours** with a sliding window of the last 24–48 hours.

**Academic precedents.** The RTB advertising literature is the closest analog: Wu et al. (KDD 2015, 2018) developed winning price prediction models for second-price display ad auctions, using mixture models and deep censored regression. Paliwal & Renov (DASFAA 2019) adapted XGBoost for censored bid data in second-price auctions. He et al. (ADKDD 2014) documented Facebook's GBDT + logistic regression hybrid for ad prediction. Notably, **Timeboost's full bid observability** (all 3 bids are visible) eliminates the censoring problem that plagues RTB prediction—a significant simplification. In the MEV space, Raun et al. (IACR ePrint 2023/1281) used LGBMRegressor to predict optimal bids in Flashbots arbitrage auctions, finding heavy-tailed profit distributions requiring separate strategies for outlier versus normal auctions.

---

## 5. Experience-Weighted Attraction learning models strategic bidder behavior directly

**Core idea.** Rather than treating bids as a generic time series, this approach models each of the 3 identifiable bidders as a strategic learning agent and predicts their next bids from estimated learning dynamics. The **Experience-Weighted Attraction (EWA)** model (Camerer & Ho, 1999) unifies reinforcement learning and fictitious play into a single framework, with parameters that control how each bidder weighs direct experience versus hypothetical payoffs and how quickly they discount old information. Given that Timeboost bidders are automated algorithms, this is the most structurally realistic model.

**Mathematical framework.** Each bidder i maintains an "attraction" A_i(b) for each candidate bid level b, updated after each round:

> A_i^t(b) = [φ · N^{t-1} · A_i^{t-1}(b) + (δ + (1−δ) · 𝟙[b was played]) · π_i(b, outcome_t)] / N^t

where φ controls memory decay, δ weights hypothetical payoffs of unchosen strategies (δ=1 gives fictitious play; δ=0 gives pure reinforcement learning), and N^t = ρ · N^{t-1} + 1 is a normalizing count. Bids are chosen via softmax: P(bid = b) ∝ exp(λ · A_i^t(b)).

The **self-tuning EWA** variant (Ho, Camerer & Chong, 2007) reduces this to a single parameter τ (Poisson sophistication level) by making φ, δ, and λ adapt endogenously to the data, and was shown to outperform quantal response equilibrium benchmarks in cross-game out-of-sample prediction.

**Feature integration.** **Realized arb profit** is the payoff signal π_i—the utility that bidder i receives from winning the express lane. **Lagged bids from all 3 bidders** are the core input: each bidder's belief about opponents is formed from their observed bid history. In a contextual extension, **Binance market data** shifts the "game" each round—beliefs become conditional on market state: μ_i^t(b_{-i} | Z_t). **Historical winning/second prices** provide the feedback signal for attraction updates.

**Key design choices.** Discretize the continuous bid space into K bins (e.g., K=50 log-spaced levels from reserve price to 10× median bid). Estimate φ, δ, ρ, λ per bidder via MLE on observed bid sequences. The **Spiliopoulos (2012, 2013) extension** adds pattern detection—detecting 2–5 period bid cycles—which is highly relevant if bidders alternate strategies. For prediction: given estimated parameters, simulate forward one round to get each bidder's bid distribution, then compute the distribution of the maximum (winning bid) and second order statistic (price paid).

**Strengths.** **Most structurally realistic** for automated bidders in a repeated game. Explicitly models the 3 identifiable players with individual learning parameters. Naturally produces autocorrelated bids (anchoring) because weight updates are incremental. Validated across many game types with strong out-of-sample prediction. The no-regret learning interpretation (Nekipelov, Syrgkanis & Tardos, 2015) provides econometric foundations for recovering valuations from bid data under minimal behavioral assumptions—tested on real Bing search auction data. Kolumbus & Nisan (2022) analyzed MWU dynamics specifically in second-price auctions, finding that the runner-up bidder **may not converge to truthful bidding**—consistent with Timeboost's observed bid suppression and declining revenue.

**Weaknesses.** Requires estimating per-bidder parameters, which is data-intensive with only 3 bidders (though Timeboost's high-frequency rounds help—~1,400 observations/day per bidder). Assumes a fixed game structure—doesn't handle bidder entry/exit gracefully. The continuous bid space must be discretized. If one bidder changes their algorithm, the model needs re-estimation. The inverse problem (inferring learning parameters from observed bids) can be ill-conditioned.

**Academic precedents.** Camerer & Ho (1999, *Econometrica*) introduced EWA. Ho, Camerer & Chong (2007, *JET*) developed self-tuning EWA. **Noti & Syrgkanis (2021, WWW)** directly addressed bid prediction in repeated auctions by modeling players as no-regret learners—they showed this outperforms ML time-series methods when auction conditions shift, evaluated on real Microsoft Bing auction data. Nekipelov, Syrgkanis & Tardos (2015, EC Best Paper) developed econometrics for learning agents, recovering valuations under no-regret assumptions. Banchio & Skrzypacz (2022) demonstrated that Q-learning and bandit algorithms produce tacit collusion in repeated auctions with few bidders—directly relevant to the observed bid suppression in Timeboost. An RL approach by the "Bidding Games" paper (arXiv:2510.14642) used PPO agents for MEV bidding on Polygon, capturing **49% of profits** alongside existing searchers.

---

## How anchoring and oligopoly dynamics shape model selection

A critical empirical finding constrains model choice: **Chui et al. (2022, *Journal of Economic Psychology*)** found that in repeated sealed-bid auctions for homogeneous goods in Macao, a 1% increase in the previous winning bid produces a **0.385% increase** in the current bid—strong anchoring. Timeboost exhibits this even more acutely because (a) the auction repeats every 60 seconds with the same participants, (b) MEV values across consecutive rounds are highly autocorrelated, and (c) with only 2–3 bidders, there is no informational competition to break the anchor.

This anchoring has a direct modeling implication: **any viable model must have strong autoregressive structure**. MS-AR (Candidate #1) captures this through φ near 1. The Kalman Filter (Candidate #2) captures it through the explicit anchoring state α_t. GPs (Candidate #3) capture it through short Matérn lengthscales. LightGBM (Candidate #4) captures it through the lag-1 winning bid feature. EWA (Candidate #5) captures it through incremental weight updates with high memory parameter φ.

The **oligopoly structure** further constrains the problem. Kolumbus & Nisan (2022) proved that in second-price auctions with no-regret learning agents, the runner-up bidder may persistently underbid—explaining Timeboost's observed revenue decline. Banchio & Skrzypacz (2022) showed that algorithmic bidders with few competitors naturally achieve tacit collusion. With **Wintermute and Selini Capital winning >90% of auctions** (Messias & Torres, 2025), prediction reduces to forecasting two dominant bidders' behavior plus occasional competition from a third.

---

## Comparative evaluation and recommended implementation order

| Criterion | MS-AR | Kalman Filter | Gaussian Process | LightGBM | EWA Learning |
|---|---|---|---|---|---|
| **Anchoring modeling** | ★★★★★ | ★★★★★ | ★★★★ | ★★★★ | ★★★★ |
| **Regime detection** | ★★★★★ | ★★ | ★★ | ★★★ | ★★★ |
| **Uncertainty quantification** | ★★★★ | ★★★★★ | ★★★★★ | ★★ | ★★★ |
| **Small-data robustness** | ★★★ | ★★★★★ | ★★★★★ | ★★★ | ★★★ |
| **Nonlinear dynamics** | ★★ | ★★ | ★★★★ | ★★★★★ | ★★★ |
| **Strategic realism** | ★★ | ★★ | ★ | ★ | ★★★★★ |
| **Interpretability** | ★★★★★ | ★★★★ | ★★★ | ★★★★ | ★★★★ |
| **Implementation ease** | ★★★★ | ★★★★ | ★★★★ | ★★★★★ | ★★★ |

**Recommended implementation order:**

1. **Start with LightGBM** (Candidate #4) as the baseline—fastest to implement, highest likely raw accuracy, and SHAP values immediately reveal which features drive bid dynamics. Use the lag-1 winning bid as a naive baseline to beat.
2. **Add MS-AR** (Candidate #1) second—if SHAP shows regime-dependent feature importance (e.g., arb profit matters only in volatile periods), MS-AR will formalize this and provide regime probabilities as a valuable meta-feature for the LightGBM.
3. **Layer in the Kalman Filter** (Candidate #2) to extract a clean latent value signal from all 3 bidders' noisy bids—this filtered value becomes a powerful additional feature for both MS-AR and LightGBM.
4. **Deploy GPs** (Candidate #3) for uncertainty quantification on the ensemble prediction—setting bid strategy as μ* + α·σ* where α controls aggressiveness.
5. **Build the EWA model** (Candidate #5) last—it requires the most careful calibration but provides the deepest insight into whether bidders are learning, colluding, or anchoring, and can predict behavior shifts that purely statistical models would miss.

## Conclusion

The Timeboost prediction problem sits at an unusual intersection of time series forecasting, auction theory, and multi-agent learning. The strongest insight from this analysis is that **the problem is not primarily a forecasting problem but a behavioral one**: with only 3 bidders whose identities are known, predicting the next winning bid reduces to predicting what 2–3 specific algorithmic agents will do next, given their learning dynamics and the current market state. This is why the EWA/no-regret learning model (Candidate #5) is the most structurally appropriate, even though LightGBM (Candidate #4) will likely achieve the best short-term predictive accuracy through brute-force pattern matching. The Noti & Syrgkanis (2021) finding that no-regret learning models outperform ML time-series methods specifically when auction conditions shift suggests that a hybrid—LightGBM for normal conditions, EWA for regime transitions—may dominate either alone. The Kalman filter's latent value extraction and the GP's uncertainty quantification serve as powerful components in an ensemble architecture rather than standalone solutions.