# Module 2: Car price data (lessons 02 and 03)

## File 1: car_price.py (data preparation)

**Goal:** load the car data, clean the names and text values, and look at each column.

```python
import pandas as pd
```
- Loads pandas, the library for tables. `pd` is its nickname.

```python
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 100)
```
- First line: don't hide columns when printing a wide table (no `...`).
- Second line: wrap the printed table at 100 characters wide so it fits the screen.

```python
df = pd.read_csv("data/cars.csv")
```
- Reads the CSV file into a table called `df` (a DataFrame).
- Mine has 11,914 rows (cars) and 16 columns.

```python
df.columns = df.columns.str.lower().str.replace(' ', '_')
```
- `df.columns` is the list of column names.
- `.str.lower()` makes them lowercase. `.str.replace(' ', '_')` swaps spaces for underscores.
- The `df.columns =` part saves the cleaned names back into the table. Without it, the change would only be printed, not saved.
- Why: names like `Engine HP` are annoying to type. `engine_hp` is easy.

```python
print(df.columns)
```
- Prints the 16 cleaned names to check.

```python
strings = list(df.select_dtypes(exclude="number").columns)
print(strings)
```
- `select_dtypes(exclude="number")` picks every column that is NOT numeric (the text ones).
- `.columns` gets their names, `list(...)` makes it a normal list.
- I get 8: make, model, engine_fuel_type, transmission_type, driven_wheels, market_category, vehicle_size, vehicle_style.
- Gotcha: in pandas 3 text columns are type `str`, not `object`, so `df.dtypes == 'object'` finds nothing.

```python
for col in strings:
    df[col] = df[col].str.lower().str.replace(' ', '_')
```
- Goes through each text column, makes every value lowercase and puts underscores for spaces.
- Why: "BMW" and "bmw" would count as different values otherwise.

```python
print(df.head())
```
- Prints the first 5 rows to check the result.

```python
for col in df.columns:
    print("Printing the name of the column:\n ", col)
    print("Printing the unique values under each column:\n", df[col].unique()[:5])
    print("Printing number of unique values under each column:", df[col].nunique())
    print()
```
- Loops over all 16 columns.
- `df[col].unique()` gives the different values with repeats removed. `[:5]` keeps the first 5.
- `df[col].nunique()` counts how many different values there are.
- Meaning: few unique values (make = 48, transmission_type = 5) means a category. Many unique values (msrp = 6,049) means a continuous number.

---

## File 2: eda.py (exploring the data)

**EDA = exploratory data analysis:** getting to know the data BEFORE building any model. There is no model in this file. It decides what to fix before one is built.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```
- numpy is for the log. pandas is for the table. matplotlib is the low-level plotting library. seaborn is built on matplotlib to make plots easier.

```python
df = pd.read_csv("data/cars.csv")
df.columns = df.columns.str.lower().str.replace(" ", "_")
strings = list(df.select_dtypes(exclude="number").columns)
for col in strings:
    df[col] = df[col].str.lower().str.replace(" ", "_")
```
- Same cleaning as File 1. Every new `.py` file starts from zero, so it has to be repeated.

```python
print("Minimum MSRP: ", df["msrp"].min())
print("Maximum MSRP: ", df["msrp"].max())
```
- Smallest and biggest price. Mine: **min = 2,000, max = 2,065,902**.
- The max is about **1,000 times** the min. That's a warning sign.

```python
plt.figure()
sns.histplot(df.msrp, bins=50)
plt.savefig("plots/01_msrp_long_tail.png")
plt.close()
```
- `plt.figure()` starts a blank canvas so plots don't mix.
- `sns.histplot(df.msrp, bins=50)` draws a histogram with 50 bars. A histogram cuts the range into buckets and the bar height is how many cars are in that bucket.
- `plt.savefig(...)` saves the image as a PNG (in a script, nothing is shown on screen).
- `plt.close()` closes the canvas.
- Result: about 9,000 of 11,914 cars sit in the first bar (roughly 2,000 to 43,000). A few cars stretch out to 2 million (the x axis `1e6` means 1,000,000). This is a **long-tail distribution**.

```python
sns.histplot(df.msrp[df.msrp < 100000], bins=50)
```
- `df.msrp < 100000` gives True or False per row. Putting it in `df.msrp[ ... ]` keeps only the cars under 100,000. This zooms into the left part.
- Result: most cars cost about 25,000 to 30,000. There's a tall spike at the minimum price (2,000), about 1,500 cars at the same price, probably a placeholder price in the data.

```python
price_logs = np.log1p(df.msrp)
```
- Adds 1 to every price, then takes the log of each. The result is a new set of numbers. `df.msrp` itself is not changed.
- Example: 2,000 becomes about 7.6, 30,000 becomes about 10.3, 2,065,902 becomes about 14.5.

```python
plt.figure()
sns.histplot(price_logs, bins=50)
plt.savefig("plots/03_msrp_log.png")
plt.close()
```
- Same plotting steps, but for the logged prices.
- Result: a bell shape (**normal distribution**) with the peak at about 10.3, which is about 30,000. The long tail is gone. The spike on the left at about 7.6 is still the 2,000 cars.
- The numbers on this x axis are logs, not prices. Translation: 8 is about 3,000, 10 about 22,000, 11 about 60,000, 14 about 1.2 million.

```python
print(df.isnull().sum())
```
- `df.isnull()` makes a True/False table: is each cell missing (NaN)?
- `.sum()` adds up each column (True = 1), giving the **number of missing values per column**.
- From the lesson, `market_category` has the most (3,742 missing), then `engine_hp` (69), `engine_cylinders` (30), `number_of_doors` (6), `engine_fuel_type` (3). Check mine matches.
- To do later: decide what to do with the missing values before training.

---

## Why we use the log (the important part)

**What the log does:** it squeezes big numbers. 2,000 to 2,065,902 is 1,000 times bigger, but after the log it is 7.6 to 14.5, only about 2 times bigger.

**Why it helps the model (linear regression):**
- Linear regression learns one **weight** per column: "each extra unit of this column adds this much to the price". The base amount is called the **intercept**.
- In real life prices grow by **percentages**. Example: +50 hp makes any car 20% more expensive.

| Car | Price before | After +50 hp | Dollars added |
|---|---|---|---|
| Cheap | 10,000 | 12,000 | +2,000 |
| Luxury | 100,000 | 120,000 | +20,000 |

- Without the log, one weight can't fit both (2,000 vs 20,000). It ends up wrong for everyone.

| Car | Log before | Log after | Added |
|---|---|---|---|
| Cheap | 9.21 | 9.39 | +0.18 |
| Luxury | 11.51 | 11.70 | +0.18 |

- With the log both go up by the same 0.18, so one weight fits both.
- A few giant prices also stop dragging the model toward themselves.
- **One line:** the log turns "grows by a percentage" into "grows by a fixed step", and linear regression can only learn fixed steps.

**Why add 1 (`log1p`):** the log of 0 doesn't exist (it gives -infinity). Adding 1 first makes it safe. My prices are all 2,000 or more, so it can't happen here, but it's a good habit.

**Notes:**
- The bell shape is not the magic. It's a sign the log worked.
- It's a helpful trick, not a law. Some models (like decision trees) don't need it.
- Later I can test it: train on raw prices and on log prices, then compare the mistakes.

---

## Plots from this lesson

### 1. Price distribution: long tail
![Histogram of msrp: long tail, most cars on the far left](plots/01_msrp_long_tail.png)

### 2. Zoom on prices below 100,000
![Histogram of msrp below 100k: hump around 25k to 30k and a spike at 2,000](plots/02_msrp_below_100k.png)

### 3. After log1p: bell shape
![Histogram of log msrp: bell shape, peak around 10.3](plots/03_msrp_log.png)
