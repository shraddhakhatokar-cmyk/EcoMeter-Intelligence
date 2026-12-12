
# Weather Feature Impact on Energy Forecasting

## 1. Research Objective

The objective of this experiment was to investigate whether adding weather features improves short-term household electricity consumption forecasting.

## 2. Dataset

- Electricity dataset: UCI Individual Household Electric Power Consumption
- Weather source: Open-Meteo Historical Weather API
- Experimental weather location: Pune, India
- Weather variables:
  - Temperature (2m)
  - Relative humidity (2m)

Important: The original household's geographical location is unknown. Pune weather was used as an experimental proxy and does not represent verified weather conditions at the original household.

## 3. Methodology

Two XGBoost models were compared:

### Model A: Without Weather
Features:
- Hour
- Day of week
- Weekend indicator
- Month
- Previous-hour consumption
- Previous-day consumption
- Previous 24-hour rolling mean

### Model B: With Weather
Model A features plus:
- Temperature
- Relative humidity

Both models used the same chronological training, validation and test periods.

## 4. Validation Results

| Metric | Without Weather | With Weather |
|---|---:|---:|
| MAE | 0.3820 | 0.3823 |
| RMSE | 0.5480 | 0.5494 |
| R² | 0.6230 | 0.6210 |

## 5. Final Test Results

| Metric | Without Weather | With Weather |
|---|---:|---:|
| MAE | 0.328482 | 0.329397 |
| RMSE | 0.473144 | 0.475017 |
| R² | 0.557314 | 0.553803 |

## 6. Findings

Adding temperature and relative humidity did not improve forecasting performance in this experiment.

The weather-based model produced slightly higher MAE and RMSE and a slightly lower R² score.

## 7. Limitations

- The original household location is unknown.
- Pune weather is not verified weather for the original household.
- The experiment therefore cannot establish the actual impact of local weather on the original household's electricity consumption.
- Results are specific to this dataset, feature set and experimental setup.

## 8. Conclusion

The experiment did not demonstrate a forecasting improvement from adding the selected weather features.

Future research should use electricity and weather data from geographically matched locations to investigate the relationship more reliably.
