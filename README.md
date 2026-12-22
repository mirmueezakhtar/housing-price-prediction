# Housing Price Prediction

This project predicts the median house value of a California district from its location, income and housing data. It compares three regression models and saves the best one.

![House values and where they are](results/exploration.png)

## Results

Scores on 3,935 districts the models have never seen:

| Model | R² | Mean error (MAE) | RMSE |
|---|---|---|---|
| Linear Regression | 0.616 | $45,199 | $61,864 |
| Decision Tree | 0.701 | $37,130 | $54,635 |
| **Random Forest** | **0.792** | **$30,476** | **$45,579** |

R² of 0.792 means the random forest explains about 79% of the differences in price between districts. On average its prediction is about $30,500 away from the real value.

<img src="results/predicted_vs_actual.png" alt="Predicted against actual prices" width="420">

![Most important features](results/feature_importance.png)

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/mirmueezakhtar/housing-price-prediction.git
cd housing-price-prediction
pip install -r requirements.txt

python -m housing.train      # takes about 30 seconds, writes the plots in results/
pytest                       # tests
```

Then predict one district. Income is in units of $10,000, so 4.5 means $45,000:

```bash
python -m housing.predict --income 4.5 --latitude 37.8 --longitude -122.2
```

Run `python -m housing.predict --help` to see the other options, such as house age and number of rooms.

## How it works

1. **Clean.** Any house worth more than $500,000 was recorded as 500,001 in the census. The real price of those 965 districts is unknown, so they are removed. That leaves 19,675 of 20,640 rows.
2. **Fill gaps.** 207 districts have no bedroom count. They get the median, calculated from training data only.
3. **New features.** Rooms per household, bedrooms per room and people per household. Raw totals mostly show how big a district is, while these ratios describe the homes.
4. **Compare.** All three models use the same pipeline and 5-fold cross-validation. The best cross-validation score wins, and the test set is only used for the final numbers.

## Project structure

```
housing/     data cleaning, training, prediction
data/        the dataset
results/     metrics and plots, written by the train command
tests/       pytest tests
```

## Limits

- The prices are from the 1990 census. The model shows how the method works, it does not give today's prices.
- It cannot predict values above $500,000, because no such prices are in the training data.
- One row is a whole district, not one house.

## Data and licence

The data comes from the 1990 US census and was first used by R. Kelley Pace and Ronald Barry in *Sparse Spatial Autoregressions* (1997). This copy, with the ocean proximity column, is from Aurélien Géron's [handson-ml2](https://github.com/ageron/handson-ml2) repository (Apache 2.0). The code is under the [MIT licence](LICENSE).
