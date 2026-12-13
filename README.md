# OptiHES: Hybrid Wind-PV-BESS Sizing and Dispatch under Hourly Market Prices

OptiHES is a Python desktop toolkit for sizing and dispatching a battery energy storage system (BESS) co-located with a grid-connected hybrid wind-PV plant. Revenue is calculated against hourly prices from the Spanish day-ahead market (OMIE).

It was developed for my Master's thesis at the Polytechnic University of Madrid (UPM, 2025). The thesis was awarded Matrícula de Honor (highest distinction) and a UPM award.

> **Thesis:** *Hibridación Eólica-Fotovoltaica-Baterías con Despacho Optimizado según Precios Horarios* ([oa.upm.es/92548](https://oa.upm.es/92548))

## What it does

1. **Loads production time series** from PVsyst (hourly CSV) and WindPRO (TXT) and merges them into one hybrid series.
2. **Builds a Hybrid Typical Year (HTY).** For each calendar month, it picks the historical year that is statistically closest to the long-term behaviour. The score combines:
   - a distribution distance for PV and wind (Finkelstein-Schafer or quantile-based),
   - the PV-wind correlation,
   - the mean hourly ramp profile,
   - an optional energy-tolerance penalty.
3. **Downloads OMIE marginal prices** for any range of years and builds a **Typical Price Year (TPY)** with the same month-by-month method.
4. **Assembles an 8760-hour operational dataset:** production and price on a common calendar.
5. **Analyses curtailment.** Technical curtailment is generation above the grid export limit. Economic curtailment is generation in low-price hours. Results come as monthly tables and an hour-by-month matrix.
6. **Optimises BESS dispatch with a MILP** (PuLP + CBC). It then runs a parametric sweep over power (MW) and duration (h) and ranks every size by NPV, IRR and payback.

## Optimisation model

For every hour *t* the model maximises merchant revenue minus throughput degradation:

$$\max \sum_t \left( \lambda_t P^{out}_t - c_{deg}\,\frac{P^{ch}_t + P^{dis}_t}{2} \right)\Delta t$$

subject to:

- **Energy balance at the point of interconnection:** $G_t + P^{dis}_t = P^{out}_t + P^{ch}_t + C_t$, where $C_t \ge 0$ is curtailment.
- **Grid export limit:** $P^{out}_t \le G_{max}$.
- **State of charge:** $SoC_{t+1} = SoC_t + \eta_{ch} P^{ch}_t \Delta t - P^{dis}_t \Delta t / \eta_{dis}$, with $SoC_{min} \le SoC_t \le SoC_{max}$ and cycle closure $SoC_T = SoC_0$.
- **No simultaneous charge and discharge:** enforced with a binary variable per hour.
- **Optional grid imports:** allowed only below a price threshold. A second binary per hour prevents importing and exporting in the same hour.

Three operating strategies are available:

| Strategy | Battery can charge from |
|---|---|
| Curtailment capture | Technical curtailment only |
| Restricted arbitrage | Technical curtailment, plus any generation when price ≤ 0 |
| Full arbitrage | Any generation, at any price |

The value of each size is the **uplift** over an optimal no-BESS baseline (which curtails at price ≤ 0). It is discounted over the project life to give NPV, IRR (by bisection) and simple payback.

## Thesis case study: Honrubia (Cuenca, Spain)

Inputs:

- **Point of connection:** 74 MW.
- **PV:** 89.76 MWp, modelled in PVsyst.
- **Wind:** 11 × Nordex N175 turbines, modelled in WindPRO.

Results:

| Strategy | Optimal BESS | NPV | IRR |
|---|---|---|---|
| Curtailment capture only | not viable | -338 k€ | n/a |
| Restricted arbitrage (price ≤ 0) | 10 MW / 50 MWh | 0.70 M€ | n/a |
| **Full arbitrage** | **30 MW / 150 MWh (5 h)** | **5.95 M€** | **10.72 %** (payback 7.3 years) |

Technical curtailment without storage was 9.74 % of generation (42.8 GWh/year). About 83 % of the BESS value comes from arbitrage.

## Installation

Requires Python 3.10 or newer, with Tkinter (included with the standard Windows and macOS installers).

```bash
pip install -r requirements.txt
python optihes.py
```

## Usage

Work through the tabs in order:

1. **PV**: load the PVsyst CSV files.
2. **Eólica**: load the WindPRO TXT files.
3. **Precios (TPY)**: download OMIE prices or load a CSV, then generate the TPY.
4. **HTY**: generate the Hybrid Typical Year.
5. **Resumen y OPS**: assemble the 8760-hour dataset.
6. **Análisis**: curtailment tables and charts.
7. **BESS Sizing**: run the sweep and export the results and the optimal dispatch.

### Input formats

- **PVsyst:** hourly CSV, `;`-separated with decimal commas. It needs a date column (`fecha`) and `E_Grid` or `EOutInv` in kW.
- **WindPRO:** TXT, `;`-separated. Column 1 is the date-time and column 2 is power in kW.
- **Price CSV (optional):** a `datetime` column and a price column in €/MWh.

No production data is included in this repository.

## Notes

- The GUI's default costs (CAPEX, OPEX, discount rate) are generic placeholders. The thesis used 200 €/kW + 120 €/kWh CAPEX, 2 €/kW·year OPEX, a 7 % discount rate, a 15-year life and 2 €/MWh degradation.
- OMIE prices are stored on a UTC hourly index. PVsyst and WindPRO series are typically in local or standard time, so check that both series use the same time convention before drawing conclusions about intraday arbitrage.
- Since 1 October 2025 the OMIE day-ahead market is quarter-hourly. The downloader averages 15-minute prices to hourly values.

## Author

**Enrique Pérez Correa**, Energy Systems Engineer · [LinkedIn](https://linkedin.com/in/enriqueperezcorrea)
