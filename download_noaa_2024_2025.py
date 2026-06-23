import os
import requests
import pandas as pd
from pathlib import Path
import calendar

def download_noaa_data():
    base_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    station = "cb1401"
    
    monthly_dir = Path("data/monthly")
    monthly_dir.mkdir(parents=True, exist_ok=True)
    
    success_months = []
    failed_months = []
    all_dfs = []
    
    # Download data from 2024-01-01 to 2025-12-31 month by month
    for year in [2024, 2025]:
        for month in range(1, 13):
            # Calculate start and end date for the month
            last_day = calendar.monthrange(year, month)[1]
            begin_date = f"{year}{month:02d}01"
            end_date = f"{year}{month:02d}{last_day:02d}"
            month_str = f"{year}-{month:02d}"
            
            # Construct API parameters
            params = {
                "begin_date": begin_date,
                "end_date": end_date,
                "station": station,
                "product": "currents_predictions",
                "units": "metric",
                "time_zone": "gmt",
                "format": "csv"
            }
            
            print(f"Downloading {month_str}...")
            try:
                response = requests.get(base_url, params=params, timeout=30)
                if response.status_code != 200:
                    print(f"  Failed: HTTP status code {response.status_code}")
                    failed_months.append(month_str)
                    continue
                
                # Check for NOAA error messages
                text = response.text
                if "error" in text.lower() or "Time" not in text:
                    print(f"  Failed: Response contains error message or lacks expected columns.")
                    failed_months.append(month_str)
                    continue
                
                # Save monthly file
                month_file = monthly_dir / f"cb1401_{year}{month:02d}.csv"
                with open(month_file, "w", encoding="utf-8") as f:
                    f.write(text)
                
                # Load dataframe and strip whitespace from headers
                df = pd.read_csv(month_file)
                df.columns = df.columns.str.strip()
                
                all_dfs.append(df)
                success_months.append(month_str)
                print(f"  Success: {len(df)} rows downloaded.")
                
            except Exception as e:
                print(f"  Error: {e}")
                failed_months.append(month_str)
                
    if all_dfs:
        merged_df = pd.concat(all_dfs, ignore_index=True)
        # Sort values by time to ensure chronological order
        if 'Time' in merged_df.columns:
            merged_df = merged_df.sort_values('Time').reset_index(drop=True)
            
        final_path = Path("data/CO-OPS__cb1401__cp_2024_2025.csv")
        merged_df.to_csv(final_path, index=False)
        
        print("\n" + "="*40)
        print(" NOAA Download Summary")
        print("="*40)
        print(f"Successful Months: {', '.join(success_months)}")
        print(f"Failed Months: {', '.join(failed_months) if failed_months else 'None'}")
        print(f"Total Rows: {len(merged_df):,}")
        
        if 'Time' in merged_df.columns:
            merged_df['Time'] = pd.to_datetime(merged_df['Time'])
            min_date = merged_df['Time'].min()
            max_date = merged_df['Time'].max()
            print(f"Final Date Range: {min_date} to {max_date}")
        else:
            print("Final Date Range: Could not determine (missing 'Time' column)")
    else:
        print("\n❌ No data was downloaded successfully.")

if __name__ == "__main__":
    download_noaa_data()
