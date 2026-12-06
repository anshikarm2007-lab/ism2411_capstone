import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data/capstone_it_helpdesk.csv")   # your dataset's file name
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())


# ── DATA QUALITY OBSERVATIONS ──
#
# 1. The dataset contains 5,000 rows and 9 columns.
#
# 2. Opened Date has 27 missing values.
#
# 3. Channel has 120 missing values.
#
# 4. Satisfaction has 702 missing values.
#
# 5. Billed Amount is stored as text instead of numbers.
#
# 6. Billed Amount contains dollar signs, commas, and negative amounts.
#
# 7. Resolution Hours has a maximum value of 9,999,
#    which needs to be investigated.
#
# These issues need to be investigated before cleaning the data.

# ── ADDITIONAL DATA INSPECTION ──

print("\nCategory values:")
print(df["Category"].value_counts(dropna=False))

print("\nPriority values:")
print(df["Priority"].value_counts(dropna=False))

print("\nChannel values:")
print(df["Channel"].value_counts(dropna=False))

print("\nDuplicate rows:", df.duplicated().sum())

print("\nNegative billed amounts:")
print(df[df["Billed Amount"].str.contains("-", na=False)][
    ["Ticket ID", "Billed Amount"]
].head(10))

print("\nLargest resolution times:")
print(df["Resolution Hours"].nlargest(10))

print("\nDuplicate Ticket IDs:", df["Ticket ID"].duplicated().sum())
# Remove duplicate tickets, keeping the first record
df = df.drop_duplicates(subset="Ticket ID", keep="first")
# Standardize category names
df["Category"] = df["Category"].str.strip().str.title()
# Convert Opened Date to date format
df["Opened Date"] = pd.to_datetime(df["Opened Date"], errors="coerce")
print("\nOpened Date data type:")
print(df["Opened Date"].dtype)

print("\nMissing dates:")
print(df["Opened Date"].isnull().sum())

# Fix the misspelled category
df["Category"] = df["Category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})
print("\nCategories after cleaning:")
print(df["Category"].value_counts())
print("Rows after removing duplicates:", df.shape[0])
# Convert Opened Date to date format
df["Opened Date"] = pd.to_datetime(df["Opened Date"], errors="coerce")
print("\nMissing dates after conversion:", df["Opened Date"].isnull().sum())
# Remove rows with missing or invalid dates
df = df.dropna(subset=["Opened Date"])
print("Rows after removing invalid dates:", df.shape[0])
print("\nMissing values after cleaning:")
print(df.isnull().sum())
# Fill missing Channel values with "Unknown"
df["Channel"] = df["Channel"].fillna("Unknown")
# Check missing values after filling Channel
print("\nMissing Channel values:", df["Channel"].isnull().sum())
print("\nSatisfaction ratings:")
print(df["Satisfaction"].value_counts(dropna=False).sort_index())
# Convert Billed Amount from text to numbers
df["Billed Amount"] = (
    df["Billed Amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Billed Amount"] = pd.to_numeric(df["Billed Amount"], errors="coerce")
# Check Billed Amount data type and missing values
print("\nBilled Amount data type:", df["Billed Amount"].dtype)
print("Missing Billed Amount values:", df["Billed Amount"].isnull().sum())
# Check negative billed amounts
print("\nNegative billed amounts:", (df["Billed Amount"] < 0).sum())
print(df[df["Billed Amount"] < 0][["Ticket ID", "Billed Amount"]].head(10))
# Check unusually large resolution times
print("\nLargest Resolution Hours:")
print(df["Resolution Hours"].nlargest(10))
# Inspect tickets with 9,999 resolution hours
print("\nTickets with 9,999 resolution hours:")
print(df[df["Resolution Hours"] == 9999])
# Check for negative resolution hours
print("\nNegative Resolution Hours:")
print((df["Resolution Hours"] < 0).sum())
# Check invalid Satisfaction ratings
print("\nInvalid Satisfaction ratings:")
print(df[~df["Satisfaction"].between(1, 5, inclusive="both")]["Satisfaction"].value_counts(dropna=False))
# ── SECTION 3: DERIVED COLUMNS ──
print("\nCurrent columns:", df.columns.tolist())
# Create a Month column
df["Month"] = df["Opened Date"].dt.month
print("\nMonth column created:")
print(df[["Opened Date", "Month"]].head())
# Create a Day of Week column
df["Day of Week"] = df["Opened Date"].dt.day_name()
print("\nDay of Week column created:")
print(df[["Opened Date", "Day of Week"]].head())
print("\nUpdated dataset shape:", df.shape)
print("\nUpdated column names:", df.columns.tolist())
# ── SECTION 4: DESCRIPTIVE SUMMARY ──
# Summary statistics for numerical columns
print("\nDescriptive Statistics:")
print(df[["Resolution Hours", "Billed Amount", "Satisfaction"]].describe())
# ── SECTION 5: BUSINESS QUESTION 1 ──
# Compare average resolution hours across support channels
# Calculate average resolution time by support channel
channel_resolution = df.groupby("Channel")["Resolution Hours"].mean()

print("\nAverage Resolution Hours by Channel:")
print(channel_resolution)
# Create chart for Business Question 1
plt.figure(figsize=(8, 5))
channel_resolution.plot(kind="bar")
plt.title("Average Resolution Hours by Support Channel")
plt.xlabel("Support Channel")
plt.ylabel("Average Resolution Hours")
plt.tight_layout()
plt.savefig("charts/chart1_resolution_by_channel.png")
plt.show()
# ── SECTION 6: BUSINESS QUESTION 2 ──
# Compare average resolution hours across ticket categories
# Calculate average resolution time by ticket category
category_resolution = df.groupby("Category")["Resolution Hours"].mean()

print("\nAverage Resolution Hours by Category:")
print(category_resolution.sort_values(ascending=False))
# Create chart for Business Question 2
plt.figure(figsize=(8, 5))
category_resolution.sort_values(ascending=False).plot(kind="bar")
plt.title("Average Resolution Hours by Ticket Category")
plt.xlabel("Ticket Category")
plt.ylabel("Average Resolution Hours")
plt.tight_layout()
plt.savefig("charts/chart2_resolution_by_category.png")
plt.show()
# ── SECTION 7: BUSINESS QUESTION 3 ──
# Compare average customer satisfaction across support channels
# Calculate average satisfaction by support channel
channel_satisfaction = df.groupby("Channel")["Satisfaction"].mean()

print("\nAverage Satisfaction by Channel:")
print(channel_satisfaction)
# Create chart for Business Question 3
plt.figure(figsize=(8, 5))
channel_satisfaction.plot(kind="bar")
plt.title("Average Customer Satisfaction by Support Channel")
plt.xlabel("Support Channel")
plt.ylabel("Average Satisfaction Rating")
plt.tight_layout()
plt.savefig("charts/chart3_satisfaction_by_channel.png")
plt.show()
# ── SECTION 8: SAVE CLEAN DATA ──
# Save cleaned dataset
df.to_csv("data/cleaned_helpdesk_tickets.csv", index=False)

print("\nCleaned dataset saved successfully!")