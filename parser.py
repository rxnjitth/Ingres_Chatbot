import pandas as pd
import numpy as np

def parse_ingres_data(file_path):
    """
    Parse INGRES groundwater data from Excel file with multi-level headers
    """
    # Read the raw data
    df_raw = pd.read_excel(file_path, sheet_name=0, header=None, skiprows=5)
    
    # Define proper column names based on the structure
    column_names = [
        'S_No',
        'District_Name',
        'Monsoon_Recharge_Rainfall',
        'Monsoon_Recharge_Other_Sources',
        'Non_Monsoon_Recharge_Rainfall',
        'Non_Monsoon_Recharge_Other_Sources',
        'Total_Annual_Recharge',
        'Total_Natural_Discharges',
        'Annual_Extractable_Resource',
        'Extraction_Irrigation',
        'Extraction_Industrial',
        'Extraction_Domestic',
        'Total_Extraction',
        'GW_Allocation_Domestic_2025',
        'Net_GW_Availability_Future',
        'Stage_Of_Extraction_Percent'
    ]
    
    # Assign column names
    df_raw.columns = column_names
    
    # Remove the first row (which has column numbers)
    df = df_raw.iloc[1:].copy()
    
    # Remove summary rows (Total(Ham), Total(Bcm))
    df = df[df['S_No'].notna()].copy()
    df = df[~df['District_Name'].str.contains('Total', na=False)].copy()
    
    # Convert numeric columns
    numeric_columns = [col for col in column_names if col not in ['S_No', 'District_Name']]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Add metadata
    df['State'] = 'Tamil Nadu'
    df['Year'] = 2025
    
    # Add category based on Stage of Extraction
    def categorize_extraction(stage):
        if pd.isna(stage):
            return 'Unknown'
        elif stage < 70:
            return 'Safe'
        elif stage < 90:
            return 'Semi-Critical'
        elif stage < 100:
            return 'Critical'
        else:
            return 'Over-Exploited'
    
    df['Category'] = df['Stage_Of_Extraction_Percent'].apply(categorize_extraction)
    
    # Reset index
    df = df.reset_index(drop=True)
    
    return df

# Parse the data
file_path = 'data/Annexure21769528582075.xlsx'
df_ingres = parse_ingres_data(file_path)

print("✅ INGRES Data Successfully Parsed!")
print("=" * 100)
print(f"\n📊 Dataset Summary:")
print(f"   - Total Districts: {len(df_ingres)}")
print(f"   - State: Tamil Nadu")
print(f"   - Year: 2025")
print(f"   - Total Columns: {len(df_ingres.columns)}")

print("\n" + "=" * 100)
print("📋 Column Names:")
print("=" * 100)
for i, col in enumerate(df_ingres.columns, 1):
    print(f"{i:2d}. {col}")

print("\n" + "=" * 100)
print("🎯 Category Distribution:")
print("=" * 100)
print(df_ingres['Category'].value_counts().to_string())

print("\n" + "=" * 100)
print("📈 Sample Data (First 5 Districts):")
print("=" * 100)
print(df_ingres[['District_Name', 'Total_Annual_Recharge', 'Total_Extraction', 
                 'Stage_Of_Extraction_Percent', 'Category']].head(10).to_string())

print("\n" + "=" * 100)
print("⚠️  Critical & Over-Exploited Districts:")
print("=" * 100)
critical_districts = df_ingres[df_ingres['Category'].isin(['Critical', 'Over-Exploited'])]
print(critical_districts[['District_Name', 'Total_Extraction', 'Annual_Extractable_Resource', 
                         'Stage_Of_Extraction_Percent', 'Category']].to_string())

# Save to CSV for easy access
output_file = 'cleaned_data/ingres_tamilnadu_2025.csv'
df_ingres.to_csv(output_file, index=False)
print(f"\n✅ Data saved to: {output_file}")

# Save statistics
print("\n" + "=" * 100)
print("📊 Key Statistics (in MCM - Million Cubic Meters):")
print("=" * 100)
stats = {
    'Total Annual Recharge': df_ingres['Total_Annual_Recharge'].sum(),
    'Total Extraction': df_ingres['Total_Extraction'].sum(),
    'Total Extractable Resource': df_ingres['Annual_Extractable_Resource'].sum(),
    'Average Stage of Extraction': df_ingres['Stage_Of_Extraction_Percent'].mean(),
    'Safe Districts': len(df_ingres[df_ingres['Category'] == 'Safe']),
    'Semi-Critical Districts': len(df_ingres[df_ingres['Category'] == 'Semi-Critical']),
    'Critical Districts': len(df_ingres[df_ingres['Category'] == 'Critical']),
    'Over-Exploited Districts': len(df_ingres[df_ingres['Category'] == 'Over-Exploited'])
}

for key, value in stats.items():
    if 'Districts' in key:
        print(f"{key:40s}: {int(value)}")
    else:
        print(f"{key:40s}: {value:,.2f}")