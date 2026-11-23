# Cross-country use cases

Health-inclusive planning loss is dollars per child:

$$\mathrm{CER} = C^{\mathrm{op}} / D + \chi (1 - \mathrm{Cures} / D), \quad \chi = 130.$$

`VSS`, `Diversification`, `EVPI`, and `Earmarking` are reductions in the penalised mean-CVaR objective ($/child). The earmarking cost freezes the portfolio at a 50/50 donor split. Sample size 200, λ grid 17, seed 20250520.

| Country | λ* | Mean loss | CVaR90 | Coverage | VSS | Diversification | EVPI | Earmarking |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| South Sudan | 0.000 | 100.35 | 110.77 | 0.927 | 3.88 | 0.00 | 0.54 | 6.00 |
| Yemen | 0.750 | 119.25 | 132.74 | 0.608 | 3.88 | 2.92 | 0.04 | 0.49 |
| Northeast Nigeria | 0.312 | 86.42 | 96.22 | 0.948 | 6.31 | 1.24 | 3.35 | 0.99 |
| Haiti | 0.062 | 104.16 | 114.19 | 0.888 | 6.04 | 0.04 | 0.12 | 2.48 |
| Philippines (BARMM) | 0.125 | 73.55 | 79.86 | 0.972 | 0.08 | 0.33 | 0.41 | 2.62 |

South Sudan's optimum is a pure CSB+ portfolio: the $68 delivered course and the 1.85 airlift premium outweigh the water penalty once flood disruptions are acknowledged, which is why the stochastic solution pulls λ below the expected-value plan. Yemen's water and fuel scarcity push λ* to the top of the feasible set. Northeast Nigeria's local RUTF supply chain produces the largest EVPI, because a one-month lead time can still act on the bimodal lean-season signal. Haiti keeps a thin RUTF pipeline — gang diversion punishes pre-positioning — so a rigid 50/50 earmark is costly. In the Philippines the early-warning gain exceeds the value of the static hedge, which is the typhoon-belt prediction.
