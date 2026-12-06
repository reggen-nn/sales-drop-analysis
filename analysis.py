import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import seaborn as sns
sns.set_theme()

df = pd.read_csv("data.csv")

# Cleaning
df.columns = df.columns.str.strip().str.title()
df.columns = df.columns.str.replace(" ", "_")
df["Discount"] = df["Discount_(%)"].rename("Discount")
df = df.drop(columns="Discount_(%)")
df["Sales"] = df["Sales_($)"].rename("Sales")
df = df.drop(columns="Sales_($)")
df["Quantity"] = df["Qty"].rename("Quantity")
df = df.drop(columns="Qty")
df["Product"] = df["Product"].str.strip().str.title()
df["City"] = df["City"].str.strip().str.title()
df["Customer_Name"] = df["Customer_Name"].str.strip().str.title()
df["Segment"] = df["Segment"].str.strip().str.title()
df["Ship_Mode"] = df["Shipmode"].rename("Ship_Mode")
df = df.drop(columns="Shipmode")
df["Ship_Mode"] = df["Ship_Mode"].str.strip().str.title()
df["Price"] = df["Price"].astype(str).str.replace("$", "", regex=False)
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Price"] = df["Price"].fillna(df["Price"].median())
df["Discount"] = df["Discount"].astype(str).str.replace("%", "", regex=False)
df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce")
df["Discount"] = df["Discount"].fillna(df["Discount"].median())
df.loc[df["Discount"] > 1, "Discount"] = df.loc[df["Discount"] > 1, "Discount"] / 100
df["Discount_Percent"] = df["Discount"] * 100
df["Order_Date"] = pd.to_datetime(df["Order_Date"])
df["Month"] = df["Order_Date"].dt.month
df["Product"] = df["Product"].fillna("Sneakers")
df["City"] = df["City"].fillna("New York")
df["Customer_Name"] = df["Customer_Name"].fillna("Alexander James")
df["Segment"] = df["Segment"].fillna("Consumer")
df = df.drop_duplicates(ignore_index=True)

# Analysis
Monthly = df.groupby("Month")["Sales"].sum()
Drop = Monthly[7] - Monthly[8]
pd.pivot_table(df, values="Sales", index="Product", columns="Month", aggfunc="sum", margins=True)
pd.pivot_table(df, values="Sales", index="City", columns="Month", aggfunc="sum", margins=True)
pd.pivot_table(df, values="Sales", index="Customer_Name", columns="Month", aggfunc="sum", margins=True)
df["Price"].corr(df["Sales"])
X = df["Price"]
plt.scatter(X , df["Sales"])
plt.xlabel("Price")
plt.ylabel("Sales")
plt.title("Price_Sales_Relation")
plt.tight_layout()
plt.savefig("Price_Sales_Relation.png", dpi=150)
plt.show()

# ML
X = df[["Price", "Discount", "Month"]]
Y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
Predictions = model.predict(X_test)
Accuracy = r2_score(y_test, Predictions)
Accuracy_Percentage = Accuracy * 100
