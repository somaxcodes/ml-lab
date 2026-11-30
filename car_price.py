
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 100)

df = pd.read_csv("data/cars.csv") #reads the csv file and stores it in the data frame with rows and columns

#print("shape:",df.shape) #prints the rows and columns
#print(df.head()) #prints the first 5 rows by default

#print(df.columns.str.lower().str.replace(" ", "_"))
#the columns are cleaned and printed but doesnt change the og df
df.columns = df.columns.str.lower().str.replace(' ', '_')
print(df.columns) #here the changes are now applied to the DF itself
#print(df.dtypes) #shows the type of every column

strings = list(df.select_dtypes(exclude="number").columns)
print(strings) #contains the columns that are not numeric
#select_dtypes(exclude="number") means "every column that isn't numeric". You should get 8 names: make, model, engine_fuel_type, transmission_type, driven_wheels, market_category, vehicle_size, vehicle_style.


for col in strings:
    df[col] = df[col].str.lower().str.replace(' ', '_')
    #goes through each column, lower cases every value under the column and adds undersore replacing spaces

print(df.head())
print("-----------------------------------------\n")
for col in df.columns:
    print("Printing the name of the column:\n ",col)
    print("Printing the unique values under each column:\n",df[col].unique()[:5])
    print("Printing number of unique values under each column:",df[col].nunique())
    print()





