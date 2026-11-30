
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/cars.csv")
df.columns= df.columns.str.lower().str.replace(" ","_")

strings = list(df.select_dtypes(exclude="number").columns)
print(strings)
for col in strings:
    df[col]= df[col].str.lower().str.replace(" ","_")

print("Minimum MSRP: ", df["msrp"].min())
print("Maximum MSRP: ", df["msrp"].max())

plt.figure() #starts a blank canvas, so this plot isnt mixed with the others
 
sns.histplot(df.msrp, bins=50) #draws histogram of price column with 50 bars
plt.savefig("plots/01_msrp_long_tail.png")
#saves pic as png file

plt.close() #closes canvas

plt.figure()
print("\nPlotting histogram for msrp below 100k in 50 bins:\n")
sns.histplot(df.msrp[df.msrp<100000], bins=50)
plt.savefig("plots/02_msrp_below_100k.png")

plt.close()

price_logs = np.log1p(df.msrp) #adds 1 to the prices and takes log of the price 

plt.figure()
sns.histplot(price_logs, bins=50)
plt.savefig("plots/03_msrp_log.png")
plt.close()

print("min:", df.msrp.min())
print("max:", df.msrp.max())
print(df.isnull().sum())