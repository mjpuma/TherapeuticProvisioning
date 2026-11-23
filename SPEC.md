# Technical Specification: Stochastic SAM Provisioning & Value of Information (VoI)

## 1. Research Question
What is the quantifiable operational and economic value of using a two-stage stochastic provisioning model coupled with Early Warning System (EWS) Bayesian updating across diverse famine and acute crisis settings—specifically measuring:
1. **Value of the Stochastic Solution (VSS):** Gains over deterministic point-forecast planning.
2. **Value of Portfolio Diversification:** Gains of mixed RUTF/CSB strategies over pure RUTF ($\lambda=1$) or pure CSB ($\lambda=0$).
3. **Value of Information (VoI / EVPI):** Marginal reduction in risk-adjusted Cost-Effectiveness Ratio ($CER$) and tail risk ($\text{CVaR}_\alpha$) as EWS signal precision ($\tau$) increases.
4. **Cost of Donor Earmarking Rigidity:** Deadweight loss of static annual allocations ($\lambda_g$) vs. rolling-horizon adaptive policies ($\lambda_{g,t}$) and siloed vs. pooled budgets.

## 2. Empirical Calibration Parameters (from Watkins & Mock, May 2025)
- **Commodities:** $k \in \{R, C\}$ where $R$ = Ready-to-Use Therapeutic Food (RUTF) and $C$ = Corn Soya Blend Plus (CSB+ / Super Cereal).
- **Baseline Unit Costs (Delivered per completed treatment course):**
  - RUTF: Mean $\$55.00$, Std $\$6.00$ (UNICEF 2024 WAP of $\$46.70$/carton of $13.8\text{ kg}$ + inland logistics).
  - CSB+: Mean $\$18.50$, Std $\$3.00$ (USDA ICPD FOB + WFP $\$2,054/\text{MT}$ delivered benchmarks; $\approx 3\times$ cheaper than RUTF).
- **Clinical Efficacy ($\rho_{k,g}$):**
  - $\rho_R = 0.85$ (insensitive to household water quality).
  - $\rho_C = 0.68 - \text{water\_penalty}$ (sensitive to contaminated water, cooking fuel scarcity, and intra-household sharing).
  - **Substitution Penalty ($\psi = 0.85$):** When CSB+ is substituted for an RUTF-allocated child during a stockout, effective recovery probability is $\psi \cdot \rho_C$.
- **Baseline Inventory & Supply Chain Friction:**
  - Holding costs: $h_R = \$1.50$/course/month, $h_C = \$0.85$/course/month.
  - Monthly spoilage/theft/aflatoxin loss: $\delta_R = 0.015$, $\delta_C = 0.035$.
  - Regular Lead Times: $L_R \sim (\mu=2.0, \sigma=0.8)$ months; $L_C \sim (\mu=1.0, \sigma=0.4)$ months.
  - Emergency Lead Times: $L_R^{\text{emerg}} = 1$ month (airlift, premium $e_R = 1.45$); $L_C^{\text{emerg}} = 0$ months (regional purchase, premium $e_C = 1.25$).

## 3. Five Empirical Country Test Cases (Operational Archetypes)
Implement each country as a calibrated preset profile in `src/scenarios_country.py`:

1. **South Sudan (Landlocked, Seasonal Flooding & Extreme Logistics Friction)**
   - **Hazard Profile:** Severe bimodal dryland/flooding peaks (SMART survey dryland profile); 60%+ of roads impassable during rainy season (Months 5–9).
   - **Key Parameters:** High inland freight & airlift premium ($e_R = 1.85$, RUTF delivered cost $\$68.00$), long RUTF lead time ($\mu_R^L = 3.0$ months), high RUTF disruption ($\pi_R = 0.28$), high CSB spoilage/moisture loss during floods ($\delta_C = 0.06$), severe water contamination penalty ($0.12$).
   - **Strategic Tension:** High airlift costs favor pre-positioned CSB+, but flood spoilage and waterborne diarrhea penalize CSB+ efficacy.

2. **Yemen (Conflict Port Blockade & Severe Fuel/Water Scarcity)**
   - **Hazard Profile:** Protracted conflict with maritime import bottlenecks (Hodeidah/Aden customs delays) and acute household cooking fuel/water shortages.
   - **Key Parameters:** Severe import disruption risk ($\pi_R = 0.35$, $\pi_C = 0.22$), high water/fuel preparation penalty for CSB+ ($0.15$, reducing $\rho_C$ to $0.53$), high caseload volatility ($\text{CV} = 0.40$).
   - **Strategic Tension:** CSB+ requires cooking fuel and clean water—both scarce in Yemen—making RUTF clinically essential despite blockade-driven stockout tails.

3. **Northeast Nigeria — Borno/Yobe (Bimodal Dryland Peaks + Local RUTF Production)**
   - **Hazard Profile:** Classic Sahelian bimodal wasting peaks (Venkat et al., 2023) combined with active insurgency access constraints and **local/regional RUTF manufacturing capacity** (e.g., Hilina/Nigerian/West African suppliers noted in UNICEF 2025 update).
   - **Key Parameters:** Shorter RUTF lead time ($\mu_R^L = 1.2$ months) and lower RUTF delivered cost ($\$49.00$) due to local procurement, moderate disruption ($\pi_R = 0.14$), moderate water penalty ($0.07$), high seasonal amplitude.
   - **Strategic Tension:** Local RUTF production shifts the frontier strongly toward RUTF, making EWS precision ($\tau$) critical for timing pre-lean-season scale-ups.

4. **Haiti (Urban Gang Blockades, Compounding Shocks & High Theft/Diversion)**
   - **Hazard Profile:** Acute urban insecurity (Port-au-Prince port/road blockades), high cargo diversion/theft risk, and compounding hurricane/cholera shocks.
   - **Key Parameters:** Elevated theft/loss rates ($\delta_R = 0.04$, $\delta_C = 0.05$), erratic lead-time variance ($\sigma_R^L = 1.2$, $\sigma_C^L = 0.8$), high cholera-driven water contamination penalty ($0.14$), moderate baseline caseload with sudden acute spikes.
   - **Strategic Tension:** Pre-positioning large inventories invites looting/spoilage ($\delta_k$), making agile rolling-horizon policies and high-precision EWS signals exceptionally valuable.

5. **Philippines — BARMM / Typhoon Belt (Rapid-Onset Climate Shocks & Strong Local Supply)**
   - **Hazard Profile:** Acute, short-duration spikes triggered by super-typhoons and conflict displacement in Mindanao (BARMM), paired with strong domestic food manufacturing and port infrastructure.
   - **Key Parameters:** Fast lead times ($\mu_R^L = 0.8$ months, $\mu_C^L = 0.5$ months), low baseline disruption ($\pi_R = 0.06$, $\pi_C = 0.04$), low water penalty in established evacuation centers ($0.04$), but extreme short-term demand spikes ($\times 2.2$ during typhoon months).
   - **Strategic Tension:** Low baseline friction favors lean inventories, so the Value of Information ($\text{VoI}$) from meteorological/typhoon early warning systems dominates static buffer stocking.

## 4. Mathematical Formulation
- **Bayesian EWS Signal:** Prior $\ln D_t \sim \mathcal{N}(\mu_{0,t}, \sigma_0^2)$. Agency observes EWS signal $\ln S_t = \ln D_t + \epsilon_t$, where $\epsilon_t \sim \mathcal{N}(0, 1/\tau)$ and $\tau \in [0, \infty)$ is EWS precision. Posterior mean/variance follow exact Normal-Normal conjugacy on the log scale.
- **Unified Budget Constraint:** $\sum_{t=1}^T \sum_{k} c_{k,t} x_{k,t} + \sum_{t=1}^T \sum_{k} e_k c_{k,t} y_{k,t} \le B_{\text{total}}$.
- **Objective Function:**
  $$\min_{\lambda} (1 - \beta)\,\mathbb{E}[CER(\lambda, \omega)] + \beta\,\text{CVaR}_\alpha[CER(\lambda, \omega)] \quad \text{s.t.} \quad \Pr(\Gamma(\lambda, \omega) \ge \kappa) \ge 1 - \epsilon$$

## 5. Target Repository Architecture
```text
sam-provisioning-voi/
├── .cursorrules
├── SPEC.md
├── README.md
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── config.py              # Base dataclasses for parameters, Markov regimes, and budgets
│   ├── scenarios_country.py   # Calibrated presets for South Sudan, Yemen, NE Nigeria, Haiti, Philippines
│   ├── bayesian_ews.py        # Log-normal conjugate updating for EWS signals (precision tau)
│   ├── famine_generator.py    # Correlated Markov regime & Monte Carlo scenario generator
│   ├── recourse_engine.py     # Two-stage & rolling-horizon inventory, substitution, emergency recourse
│   ├── risk_dominance.py      # FOSD, SSD, Mean-CVaR solver, and coverage chance-constraint checker
│   └── benchmarks.py          # VSS, Portfolio Diversification, VoI/EVPI, and Earmarking Rigidity metrics
├── experiments/
│   ├── run_country_use_cases.py # Compares optimal lambda*, CER, CVaR, VSS, and EVPI across all 5 countries
│   └── sensitivity_maps.py      # Generates 2D switching maps: (pi_R vs beta) and (tau vs budget)
├── plotting/
│   └── generate_figures.py    # Publication-ready Matplotlib/Seaborn figures (300 DPI)
└── tests/
    ├── test_bayesian_ews.py
    ├── test_country_presets.py
    ├── test_recourse_engine.py
    └── test_risk_dominance.py
```
