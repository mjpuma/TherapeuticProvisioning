<p align="center"><img src="assets/therapeutic-provisioning-logo-new.png" alt="TherapeuticProvisioning: a sealed RUTF sachet and an open CSB+ sack on one budget, under an early-warning arc" width="720"></p>

# TherapeuticProvisioning

**Research status: In development. Unpublished.** The code and scenario results are exploratory research outputs, not validated operational guidance for clinical care or humanitarian procurement.

> **To revisit: proposed model changes.** A check of the country settings against the Response Choice Atlas (December 2026) found seven places where real decisions point away from the model, among them stock lost in place during floods, an airlift that is itself closed during a blockade, and Haiti's locally made RUTF. None has been applied, so the locked study and the paper's tables are unchanged. The list, with the atlas evidence for each item, is at the end of [`docs/atlas-check.md`](docs/atlas-check.md#proposed-changes-for-the-authors-to-decide); decide on it before the next locked run.

How much ready-to-use therapeutic food (RUTF) to buy, and how much fortified blend (CSB+), when both come out of one famine-year budget.

RUTF needs no household water and recovers about 85 percent of children on the severe protocol. CSB+ costs about a third as much and recovers fewer children when water or fuel is missing. Money spent pre-positioning RUTF cannot buy CSB+ later, and cannot sit as cash for an airlift. Floods, blockades and the lean season move caseload, prices, delays and pipeline losses in the same months. An early-warning signal updates a log-normal caseload prior by exact normal–normal conjugacy. The code reports four numbers, in dollars per child: the value of planning against the distribution of years rather than the average year, the value of a mixed purchase, the value of the warning, and the cost of a donor rule that freezes the mix at half RUTF.

The five settings are South Sudan, Yemen, Northeast Nigeria, Haiti and the Philippines (BARMM). Each also appears as a case in the [Response Choice Atlas](https://mjpuma.github.io/response-choice-atlas/), and [`docs/atlas-check.md`](docs/atlas-check.md) checks the settings against it. They share a donor allocation per child and a common clinical baseline. They differ in the constraint that binds: inland airlift, household water, local RUTF manufacture, theft, or a typhoon lead time short enough to act on. Catalogue moments follow Watkins and Mock (May 2025), recorded in `SPEC.md`. The tables below use 200 scenarios, a 17-point grid on the RUTF share, and seed `20250520`.

## Install

```bash
git clone https://github.com/mjpuma/TherapeuticProvisioning
cd TherapeuticProvisioning
python -m pip install -e .
```

Python 3.11 or newer. Dependencies are numpy, scipy, pandas, matplotlib, seaborn and pytest.

## Quick start

```python
from src.scenarios_country import load_country
from src.benchmarks import study_country

metrics, decision, _ = study_country(
    load_country("yemen"),
    n_scenarios=200,
    grid_size=17,
    seed=20250520,
)
print(metrics.country_name, metrics.lam_star, metrics.vss, metrics.evpi)
```

`lam_star` is the RUTF share of the regular pipeline. `0` means the plan buys only CSB+. `1` means it buys only RUTF. Yemen's optimum is `0.75`.

To rebuild the country table, the sensitivity surfaces and the figures:

```bash
python -m pytest
python -m experiments.run_country_use_cases
python -m experiments.sensitivity_maps
python -m plotting.generate_figures
python -m plotting.generate_report_figures
```

`pytest` fails on warnings. Tables go to `results/`. Figures go to `figures/` at 300 dpi. The article and the supplement are in `paper/` (`main.tex`, `supplement.tex`).

## What a share of zero means

South Sudan's optimum is \(\lambda^{\star} = 0\). The regular pipeline is entirely CSB+. A delivered RUTF course there costs \$68, the planning lead is 3 months, about 28 percent of regular RUTF shipments are disrupted, and the airlift costs 1.85 times the delivered price and arrives a month late, so it does not feed the cohort that already missed a course. Children on the severe protocol, about 40 percent of caseload, receive CSB+ at the substitution penalty. Coverage is 0.93 because the cheaper course stretches the grant. The average-year plan still pre-positions RUTF at a share of 0.375, because that year has no flood loss. Putting the floods back in costs \$3.88 per child. A frozen half-and-half purchase costs \$6.00 per child.

## Country settings

| Key | Setting | What binds |
| --- | --- | --- |
| `south_sudan` | Landlocked floods, months 5–9 | Airlift premium 1.85, RUTF \$68, lead 3.0 months, RUTF disruption 0.28, CSB+ spoilage 0.06, water penalty 0.12 |
| `yemen` | Port blockade, little household fuel or water | RUTF disruption 0.35, CSB+ disruption 0.22, water penalty 0.15 so CSB+ efficacy is 0.53, caseload CV 0.40 |
| `ne_nigeria` | Bimodal Sahelian peaks, local RUTF | Lead 1.2 months, RUTF \$49, disruption 0.14, water penalty 0.07 |
| `haiti` | Urban blockades, theft, cholera | Spoilage 0.04 and 0.05, lead-time s.d. 1.2 and 0.8 months, water penalty 0.14, RUTF disruption 0.34 |
| `philippines` | BARMM typhoon belt, working ports | Leads 0.8 and 0.5 months, disruption 0.06 and 0.04, water penalty 0.04, typhoon months at 2.2 times a quiet month |

## Planning model

Commodities are \(k \in \{R, C\}\). Month-\(t\) caseload is \(D_t\). The annual decision is an RUTF procurement share \(\lambda \in [0, 1]\). A share \(\sigma\) of caseload is on the severe protocol. Those children recover with probability \(\rho_R = 0.85\) on RUTF and with probability \(\psi \rho_C\) if CSB+ is substituted, with \(\psi = 0.85\). The rest are treated with CSB+. RUTF on hand goes to the severe protocol first. \(\rho_C = 0.68\) minus the country's water penalty, and drought or conflict lowers it further.

CSB+ bought in emergency arrives the same month. RUTF airlift arrives after one month, so a missed cohort is not repaired by the flight that restocks the pipeline.

### Early warning

\[
\ln D_t \sim \mathcal{N}(\mu_{0,t}, \sigma_0^2), \qquad
\ln S_t = \ln D_t + \varepsilon_t, \qquad
\varepsilon_t \sim \mathcal{N}(0, 1/\tau).
\]

\[
\sigma_n^2(\tau) = \bigl(\sigma_0^{-2} + \tau\bigr)^{-1}, \qquad
\mu_n = \sigma_n^2 \bigl(\sigma_0^{-2}\mu_{0,t} + \tau \ln S_t\bigr).
\]

\(\tau = 0\) leaves the prior unchanged. As \(\tau \to \infty\), the posterior variance goes to zero and the posterior mean goes to \(\ln S_t\). Variance falls at every increase in \(\tau\). An order placed at \(t\) uses the posterior predictive distribution of demand at the arrival month \(t + L_k\). A buffer for uncertain lead time stays in the order as \(\tau\) rises. Only the demand quantile shrinks.

### Budget and loss

Regular orders \(x_{k,t}\) and emergency orders \(y_{k,t}\) share one grant when the money is pooled:

\[
\sum_{t=1}^{T}\sum_k c_{k,t} x_{k,t}
+ \sum_{t=1}^{T}\sum_k e_k c_{k,t} y_{k,t}
\le B.
\]

An earmarked grant splits \(B\) into two silos. Every country receives the same dollars per child-month: 1.35 times the global half-and-half catalogue cost \(\tfrac12(55 + 18.50) = 36.75\). Local prices then decide how many courses that grant buys.

At those prices the classical ratio of expenditure to children cured is lowest for a pure CSB+ purchase. The loss used here also charges an unrecovered child at \(\chi = 130\) dollars:

\[
\mathrm{CER}(\lambda, \omega)
= \frac{C^{\mathrm{op}}(\lambda, \omega)}{D(\omega)}
+ \chi\left(1 - \frac{\mathrm{Cures}(\lambda, \omega)}{D(\omega)}\right).
\]

The open-loop search solves

\[
\min_{\lambda}\ (1 - \beta)\,\mathbb{E}[\mathrm{CER}]
+ \beta\,\mathrm{CVaR}_{\alpha}[\mathrm{CER}]
\quad\text{s.t.}\quad
\Pr(\Gamma \ge \kappa) \ge 1 - \epsilon,
\]

with \(\beta = 0.5\), \(\alpha = 0.90\), \(\kappa = 0.50\) and \(\epsilon = 0.25\). \(\Gamma\) is ration coverage: children who receive a course, divided by caseload. A shortfall of the chance constraint is penalised at \$150 per unit of probability. On this design the penalty is zero at every reported optimum. \(\mathrm{CVaR}_{0.90}\) is the mean of the upper tenth of the loss sample.

Famine paths are drawn from a three-state Markov chain (normal, drought, conflict or blockade). The state shifts caseload, prices, lead times and disruption probabilities together. Drought is the climate state: floods, the Sahelian lean season, hurricanes, or typhoons, depending on the country. A disruption removes 45 percent of that month's regular arrival. Emergency arrivals are exempt.

### The four gaps

\(J\) is the penalised mean–CVaR objective on the stochastic panel.

- **Value of the stochastic solution.** \(\lambda^{\mathrm{EV}}\) minimises the point-forecast rule on the single average year. \(\mathrm{VSS} = J(\lambda^{\mathrm{EV}}) - J(\lambda^{\star})\).
- **Diversification.** \(\min\{J(0), J(1)\} - J(\lambda^{\star})\).
- **Value of information.** Under the rolling rule anchored at \(\lambda^{\star}\), \(\mathrm{EVPI} = J(\tau = 0) - J(\tau = \infty)\). The curve at finite \(\tau\) splits the gain into mean loss, \(\mathrm{CVaR}_{0.90}\), leftover stock, and emergency premia plus missed courses.
- **Earmarking.** \(J(\lambda = 1/2) - J(\lambda^{\star})\), the loss from freezing the annual mix at half RUTF.

## Findings

Losses and gaps are dollars per child. Coverage is the mean ration-coverage rate.

| Country | \(\lambda^{\star}\) | Mean loss | \(\mathrm{CVaR}_{90}\) | Coverage | VSS | Diversification | EVPI | Earmarking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| South Sudan | 0.00 | 100.35 | 110.77 | 0.927 | 3.88 | 0.00 | 0.54 | 6.00 |
| Yemen | 0.75 | 119.25 | 132.74 | 0.608 | 3.88 | 2.92 | 0.04 | 0.49 |
| NE Nigeria | 0.31 | 86.42 | 96.22 | 0.948 | 6.31 | 1.24 | 3.35 | 0.99 |
| Haiti | 0.06 | 104.16 | 114.19 | 0.888 | 6.04 | 0.04 | 0.12 | 2.48 |
| Philippines | 0.13 | 73.55 | 79.86 | 0.972 | 0.08 | 0.33 | 0.41 | 2.62 |

The shares follow the constraint that binds.

- **South Sudan.** Pure CSB+. The mix has no value once flood losses are in the distribution. The average-year plan still buys RUTF, and that mistake is worth \$3.88 per child. The half-share freeze is the most expensive rigidity in the study, \$6.00.
- **Yemen.** Share 0.75. The mix beats both pure plans by \$2.92 per child. The average year pushes the share to 0.81; putting the blockade back in is worth \$3.88. A perfect demand signal adds \$0.04, because the lead is long and the annual share is already high. Coverage is 0.61. The grant is buying the dearer course.
- **Northeast Nigeria.** Share 0.31, on the stochastic order rule. Local RUTF at \$49 and a 1.2-month lead make this the interior hedge, and the largest information value in the study, \$3.35 per child. From no signal to a precision of 40, mean loss falls by about \$2.45 per child. Most of that is fewer emergency premia and fewer missed courses.
- **Haiti.** Share 0.06. Theft and a wandering lead time (\(\sigma(L_R) = 1.2\) months) keep the RUTF pipeline thin. The average-year plan ignores diversion and chooses 0.75, which costs \$6.04 per child. Once the annual share is right, the demand signal is worth \$0.12. The half-share freeze still costs \$2.48.
- **Philippines.** Share 0.125, coverage 0.97. Rewriting the annual plan is worth \$0.08. The typhoon warning is worth \$0.41. With leads under a month, the signal can still change the shipment.

On a Yemen calibration the optimal share falls as the probability of an RUTF pipeline break rises, from a pure RUTF plan at low disruption to the 0.25–0.50 range at a break probability of 0.45. In Nigeria, mean loss on the rolling rule falls with signal precision at every budget scale from 0.9 to 2.0 times the baseline grant. The lowest cell is the baseline grant at high precision, not the largest grant. The order rule spends a looser envelope, and past a point the extra courses add more to expenditure per child than to recoveries.

Northeast Nigeria's loss distributions cross. Neither pure plan first-order dominates the other. The mix lies to the left through most of the distribution and second-order dominates pure RUTF. Haiti's coverage–loss curves, static earmarked against rolling pooled, occupy the same region and cross. Pooling does not win at every share. The earmarking number above is the cost of being held at one half.

## How this connects to REW and the Response Choice Atlas

TherapeuticProvisioning is one of the decision models in Rethinking Early Warning (REW), an exploratory effort to start early warning from the decisions organizations actually make. REW is organized as a five-node cycle: consult partners on how they decide, configure, monitor, assemble the evidence for a human decision, and learn from each decision. This model belongs to the decision step (node 4): it shows what a warning is worth for one recurring nutrition decision, how much RUTF to buy against CSB+, and what a donor rule costs.

The [Response Choice Atlas](https://github.com/mjpuma/response-choice-atlas) ([map](https://mjpuma.github.io/response-choice-atlas/)) is the empirical companion. It catalogs decisions in real emergencies from public documents, with the passage behind each one, including all five settings used here: Northeast Nigeria (Maiduguri flood, 2024), Haiti (2024), the Philippines (Fung-wong, 2025), South Sudan (floods, 2024) and Yemen (blockade, 2017). [`docs/atlas-check.md`](docs/atlas-check.md) compares each country setting with what the atlas records, and lists proposed changes for the authors to decide. None has been applied: the tables above are the locked study.

Both repositories are exploratory research outputs, not operational guidance.

### Shared terms

The two repositories use the same words for the same things.

| Term | Meaning here |
| --- | --- |
| RUTF | Ready-to-use therapeutic food, for severe acute malnutrition (the severe protocol). Needs no water or cooking. |
| CSB+ | Corn-soya blend plus (Super Cereal), a fortified blended food. Needs clean water and cooking fuel. The atlas also records other specialized nutritious foods (SQ-LNS, locally made blends such as Tom Brown). |
| SAM, MAM | Severe and moderate acute malnutrition. |
| SC, OTP, TSFP | Stabilization centre (inpatient), outpatient therapeutic programme, targeted supplementary feeding programme: the sites where RUTF and blended foods are given. |
| Pre-positioning | Buying and moving stock before the shock. In this model, the regular pipeline. |
| Emergency purchase or airlift | Buying after the shock at a premium. In this model, the recourse order. |
| Trigger | A pre-agreed threshold that releases money or action. In the atlas, a decision driver; here, an early-warning signal of precision τ. |
| Earmarking | A donor rule that fixes the split between commodities. |

## Repository

```text
src/config.py                 Parameters, budget modes, Markov regime
src/scenarios_country.py      The five countries
src/bayesian_ews.py           Log-normal conjugate early-warning update
src/famine_generator.py       Correlated Monte Carlo paths
src/recourse_engine.py        Open-loop and rolling-horizon recourse
src/risk_dominance.py         FOSD, SSD, mean–CVaR, chance constraint
src/benchmarks.py             VSS, diversification, value of information, earmarking
experiments/                  Country table and sensitivity surfaces
plotting/                     Journal figures and the report figures
paper/                        Article (main.tex) and supplement (supplement.tex)
results/                      Tables from the locked study
figures/                      300 dpi figures
tests/                        Dominance, conjugacy, budget, country optima
assets/                       Logo
SPEC.md                       Calibration specification
docs/atlas-check.md           Country settings checked against the Response Choice Atlas
```

## Tests

`tests/test_bayesian_ews.py` checks conjugacy, the limits \(\tau = 0\) and \(\tau \to \infty\), and that posterior variance falls at every step in \(\tau\). `tests/test_risk_dominance.py` checks first- and second-order dominance, CVaR, and the chance constraint, including a pair of samples that cross. `tests/test_recourse_engine.py` checks budget conservation, the substitution identity \(\psi\rho_C\), the one-month RUTF airlift, and the health-inclusive loss. `tests/test_country_presets.py` checks the specification's numerical inputs and that the locked study ranks the optima

\[
\lambda^{\star}_{\text{South Sudan}}
< \lambda^{\star}_{\text{Haiti}}
< \lambda^{\star}_{\text{Philippines}}
< \lambda^{\star}_{\text{NE Nigeria}}
< \lambda^{\star}_{\text{Yemen}},
\]

with a positive value of the stochastic solution, a positive value of perfect information, and a positive earmarking cost in every country.

## License

MIT.
