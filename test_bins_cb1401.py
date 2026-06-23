import os
import urllib.request
import urllib.error
import re
import pandas as pd

def fetch_data(url):
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response:
        return response.read()

def main():
    base_url = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    params_bin0 = (
        "?begin_date=20240101"
        "&end_date=20240107"
        "&station=cb1401"
        "&product=currents_predictions"
        "&units=metric"
        "&time_zone=gmt"
        "&format=csv"
        "&bin=0"
    )
    url_bin0 = base_url + params_bin0
    
    print("Testing NOAA Station cb1401 with bin=0...")
    print("URL:", url_bin0)
    
    os.makedirs("data", exist_ok=True)
    csv_path = os.path.join("data", "test_cb1401_all_bins.csv")
    
    data = None
    supports_multiple_bins = False
    
    try:
        data = fetch_data(url_bin0)
        # Check if response contains error text instead of CSV headers
        text_check = data.decode('utf-8', errors='ignore')
        if "error" in text_check.lower() or "Error" in text_check:
            print("Request succeeded but response contains error message:")
            print(text_check.strip())
            data = None
        else:
            print("Request with bin=0 succeeded! Station supports multiple bins or returned data directly.")
            supports_multiple_bins = True
    except urllib.error.HTTPError as e:
        print(f"Request with bin=0 failed with HTTP Error {e.code}: {e.reason}")
        try:
            error_body = e.read().decode('utf-8', errors='ignore')
            print("Response body:", error_body.strip())
            if "Available bin number" in error_body:
                print("Conclusion: NOAA station cb1401 does NOT support multiple current bins/depths via bin=0.")
                match = re.search(r"Available bin number of cb1401:\s*([0-9, ]+)", error_body)
                if match:
                    available_bins = match.group(1).strip()
                    print(f"Available bin(s): {available_bins}")
        except Exception as ex:
            print(f"Failed to read error body: {ex}")
            
    if data is None:
        print("\nFalling back to default query (without bin parameter) to retrieve station data...")
        params_fallback = (
            "?begin_date=20240101"
            "&end_date=20240107"
            "&station=cb1401"
            "&product=currents_predictions"
            "&units=metric"
            "&time_zone=gmt"
            "&format=csv"
        )
        url_fallback = base_url + params_fallback
        print("Fallback URL:", url_fallback)
        try:
            data = fetch_data(url_fallback)
            print("Fallback request succeeded.")
        except Exception as e:
            print(f"Fallback request failed: {e}")
            return
            
    # Save the data to file
    with open(csv_path, 'wb') as f:
        f.write(data)
    print(f"Saved output to: {csv_path}")
    
    # Load and print statistics
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return
        
    df.columns = df.columns.str.strip()
    
    print("\n" + "="*40)
    print(" NOAA Station cb1401 Data Statistics")
    print("="*40)
    print(f"Number of rows: {len(df)}")
    print(f"Column names: {list(df.columns)}")
    
    # Unique Bin values
    if 'Bin' in df.columns:
        bins = df['Bin'].unique()
        print(f"Unique Bin values: {list(bins)}")
    else:
        print("Unique Bin values: Column 'Bin' not found")
        
    # Unique Depth values
    if 'Depth' in df.columns:
        depths = df['Depth'].unique()
        print(f"Unique Depth values: {list(depths)}")
        depth_varies = len(depths) > 1
        print(f"Whether depth varies: {depth_varies}")
    else:
        print("Unique Depth values: Column 'Depth' not found")
        print("Whether depth varies: Unknown")
        
    # Unique meanFloodDir values
    if 'meanFloodDir' in df.columns:
        print(f"Unique meanFloodDir values: {list(df['meanFloodDir'].unique())}")
    else:
        print("Unique meanFloodDir values: Column 'meanFloodDir' not found")
        
    # Unique meanEbbDir values
    if 'meanEbbDir' in df.columns:
        print(f"Unique meanEbbDir values: {list(df['meanEbbDir'].unique())}")
    else:
        print("Unique meanEbbDir values: Column 'meanEbbDir' not found")
        
    # Min/max velocity
    velocity_col = None
    for col in ['Velocity_Major', 'velocity', 'Velocity']:
        if col in df.columns:
            velocity_col = col
            break
            
    if velocity_col:
        min_vel = df[velocity_col].min()
        max_vel = df[velocity_col].max()
        print(f"Min velocity: {min_vel}")
        print(f"Max velocity: {max_vel}")
    else:
        print("Min/max velocity: Velocity column not found")

if __name__ == "__main__":
    main()
