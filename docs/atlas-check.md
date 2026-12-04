# Checking the country settings against the Response Choice Atlas

**Status: exploratory, 4 December 2026.** This note compares each country setting in `src/scenarios_country.py` with what the [Response Choice Atlas](https://mjpuma.github.io/response-choice-atlas/) records about real decisions in a comparable emergency. The atlas is a catalog of decisions taken from public documents, with the passage behind each one; its row IDs are given below so every claim can be traced. Nothing here changes a parameter. Proposed changes are listed at the end for a decision by the authors, because changing them changes the locked study and the paper's tables.

How to read the verdicts:

- **Supported**: the atlas records events consistent with the setting.
- **Not tested**: the atlas has nothing that bears on it. Most prices, efficacies and caseload variances fall here; the atlas records decisions, not costs or outcomes.
- **Tension**: the atlas records something the setting does not allow for, or points the other way.

The atlas passages were checked against their sources on 3 December 2026 for Haiti and the Philippines and on 4 December for the other cases.

One caution applies throughout. Each atlas case is a single emergency, while each setting describes a typical year in a setting. A single case can show that something happens; it cannot show how often.

## Northeast Nigeria (atlas case: Maiduguri flood, September 2024)

| Setting | What the atlas records | Verdict |
| --- | --- | --- |
| Bimodal lean-season peaks, high seasonal amplitude | MSF Maiduguri admissions in April at 1,250, double April 2023 (NGA-I03); a SMART survey in August found almost a quarter of children acutely malnourished (NGA-I04) | Supported |
| Disruption removes part of a month's **arrivals** (π_R = 0.14) | The flood destroyed stock **already in place**: three warehouses holding nutrition commodities flooded (NGA-I08), and 13 supplementary feeding sites, 4 of 10 stabilization centres and 25 of 64 outpatient sites were suspended (NGA-MF24-10, NGA-MF24-07) | Tension: the model has no loss of stock on hand and no loss of treatment capacity |
| Emergency RUTF airlift arrives after one month | 700 cartons of RUTF flown to Dikwa by UNHAS 17 days after the dam failed (NGA-MF24-12) | Supported, and if anything faster |
| Water penalty 0.07 | Cholera declared on 4 October 2024, about three weeks after the flood (NGA-I10); MSF water and sanitation response (NGA-MF24-16) | Tension in flood months: 0.07 looks low once a flood regime starts |
| Local or regional RUTF manufacture (US$49, lead 1.2 months) | No atlas document says where the RUTF came from. A locally made fortified blend (Tom Brown) was distributed through nutrition centres (NGA-MF24-26) | RUTF sourcing not tested; local blended food supported |
| Early-warning value is highest here (EVPI US$3.35 per child) | One of 27 decision documents cites any information available beforehand; none cites the flood outlook, the MSF admissions data or the August SMART survey | Not a test of the model's value of information, but a warning: the value is only realized if the signal reaches the order |

## Haiti (atlas case: armed-group offensive, March to June 2024)

| Setting | What the atlas records | Verdict |
| --- | --- | --- |
| High RUTF disruption (0.34) and erratic lead times (σ = 1.2 months) | Port and airport closed from March; UNICEF said 58,000 severely wasted children in the metropolitan area could not be reached with supplies (HTI-24LS-15); WFP advocacy for port reopening (HTI-24LS-05) | Supported |
| Theft and diversion (δ_R = 0.04, δ_C = 0.05) | A container was looted at the Port-au-Prince port (map layer); no rate can be inferred | Supported as an event; the rate is not tested |
| Emergency airlift after one month at premium 1.60 | The main airport was closed from March to late May. UNICEF opened an air bridge and a hub in Cap-Haïtien only on 18 to 21 May (HTI-24LS-23) | Tension: during a blockade the airlift itself can be closed for longer than a month |
| No local RUTF option | UNICEF switched to **in-country sourcing of RUTF** on 22 May 2024 (HTI-24LS-24) | Tension: a domestic RUTF source existed and was used when imports stopped |
| Cholera water penalty 0.14 | Cholera was not prominent in the March to June 2024 window; UNICEF flew 38 tonnes of health and cholera supplies (HTI-24LS-23) | Not tested in this window |

## Philippines (atlas case: Super Typhoon Fung-wong, November 2025)

| Setting | What the atlas records | Verdict |
| --- | --- | --- |
| BARMM, Mindanao | The atlas case is in Luzon and Bicol (landfall in Aurora) | Different region; read the rest with that in mind |
| Fast RUTF lead (0.8 months) | Requests for F-75 and RUTF processed on 11 November (PHL-I16); stock-outs of nutrition supplies reported 13 November (PHL-I18); procurement under way 3 December (PHL-I21); 1,250 boxes of RUTF deployed on 17 December (PHL-FW25-12), about five weeks after the requests | Tension: closer to 1.2 months than 0.8 in this event |
| Typhoon warning changes the shipment (EWS worth US$0.41 per child) | Forecasts crossed thresholds three to four days before landfall (PHL-I04 to I08) and triggered cash and shelter actions. UNICEF pre-positioned general emergency supplies on 7 November (PHL-FW25-25). No nutrition-specific pre-positioning is recorded | Tension: the warning existed but was not used for nutrition supplies |
| Low baseline disruption, strong domestic supply | Government family food packs moved by 141 trucks (PHL-FW25-10) | Supported for food; not tested for RUTF |

## South Sudan (atlas case: floods, 2024)

| Setting | What the atlas records | Verdict |
| --- | --- | --- |
| Floods in months 5 to 9 | The 2024 floods grew from 472,000 people affected on 29 August to 1.4 million on 31 October (SSD-I05, SSD-I08); UNICEF expected peak flooding in November and December | Tension: in 2024 the flood months ran later than May to September |
| Long RUTF lead (3.0 months) and high RUTF disruption (0.28) | WFP's audit says 40% of the required food stock had not reached pre-positioning sites by June (SSD-FL24-01); its own brief says 72% of target was in place | Supported for food; RUTF itself not recorded |
| Airlift premium 1.85 | WFP says it doubled airdrop deliveries in the 2024 lean season because food was not in the country in time, adding US$30 million (news release, 1 November 2024; its audit puts the cost at US$30.5 million for 12,500 tonnes), and appealed for US$404 million to pre-position by road before the 2025 rains (SSD-FL24-12) | Supported in direction; the premium is not tested |
| CSB+ spoilage in floods (0.06) and water penalty (0.12) | Cholera declared in Renk on 28 October (SSD-I07); CERF-funded projects switched supplies to cholera kits | Water penalty supported; spoilage not tested |
| One pooled grant | The US$10 million CERF flood allocation (with US$5 million from the country fund) funded health, reproductive health, water and sanitation and shelter, and **no nutrition project** (SSD-FL24-07) | Tension: in practice the money for a flood may not reach nutrition at all |

## Yemen (atlas case: blockade of all ports, November 2017)

| Setting | What the atlas records | Verdict |
| --- | --- | --- |
| Severe import disruption (π_R = 0.35, π_C = 0.22) | All ports closed on 6 November; southern ports reopened 12 November; Al Hudaydah and Sanaa airport reopened to humanitarian cargo from 23 November (YEM-BL17-01, -04, -09). 29 vessels with nearly half a million tonnes were held off by 15 November (YEM-I06) | Supported. A three-week closure of the main ports removes most of a month's northern arrivals, close to the model's 45% loss in a disrupted month |
| CSB+ penalized by scarce fuel and water (0.15) | Fuel up as much as 60% overnight (YEM-I03); trucked water in Sanaa up 133% (YEM-I04) | Supported |
| Emergency airlift after one month | UN flights reached Sanaa only on 25 November, 19 days into the closure (YEM-BL17-07, -11) | Roughly supported, but the airlift was itself closed for most of that time |
| A demand signal adds little (EVPI US$0.04) | The closure came two days after a missile was fired at Riyadh. FEWS NET's October outlook had named port closure as the worst case (YEM-I02). Agencies' stocks, not caseload forecasts, were the binding information: Save the Children had five containers stuck in Aden (YEM-BL17-05); the IRC had three months of nutrition supplies left (YEM-BL17-08) | Consistent: the uncertainty that mattered was supply, not demand |

## What the atlas cannot test

Prices and delivered costs, clinical efficacy and the substitution penalty, the share of caseload on the severe protocol, caseload variance, holding costs, the donor grant per child, and the chance constraint. These come from Watkins and Mock (May 2025) and the sources in `SPEC.md`.

## Proposed changes, for the authors to decide

None of these has been made. Each would change the locked study.

1. **A stock-loss event.** Let a flood or conflict regime destroy a share of stock on hand and suspend a share of treatment capacity, not only reduce arrivals (Northeast Nigeria 2024; South Sudan nutrition sites; Haiti looting).
2. **Airlift availability by regime.** In a blockade regime, make the emergency airlift unavailable or later than one month (Haiti 2024: about 2.5 months; Yemen 2017: 19 days).
3. **A local RUTF option for Haiti.** Allow emergency purchase of locally made RUTF when imports stop (UNICEF, May 2024).
4. **Water penalty by regime.** Raise the water penalty in flood months where cholera follows floods (Northeast Nigeria, South Sudan).
5. **South Sudan flood months.** Check months 5 to 9 against several flood years; 2024 peaked from September to December.
6. **Philippines lead time.** Test RUTF lead at 1.2 months in typhoon months, and either move the setting to Luzon or say that the atlas case is outside BARMM.
7. **A supply-disruption signal.** The atlas suggests that, in blockades, a signal about the pipeline (ships held, ports closed, stocks left) matters more than a caseload signal. The model's warning is about caseload only. A candidate data source is IMF PortWatch, which gives daily port calls and trade estimates from AIS vessel data since 2019, plus transits through chokepoints such as Bab el-Mandeb; the atlas maps now link to the PortWatch page for each port.

## A possible sixth setting

The Dry Corridor of Guatemala and Honduras (atlas case, 2025 to 2026) is the only atlas case where a pre-agreed trigger bought nutrition supplies before the shock: Honduras's anticipatory action framework set US$400,000 for screening, therapeutic food and complementary food, activated on 5 March 2026 on seasonal forecasts (CDC-DR26-05). That is close to the model's rolling rule with a forecast signal, and could serve as a setting where the warning is already wired to the order.
