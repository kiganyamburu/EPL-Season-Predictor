import os
import re
import time
import requests
import pandas as pd

_FPL_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
    ),
    'Accept': 'application/json',
}

# Define the team name mapping to ensure consistency between ICS and football-data.co.uk names
TEAM_NAME_MAP = {
    'Arsenal': 'Arsenal',
    'Arsenal FC': 'Arsenal',
    'Aston Villa': 'Aston Villa',
    'Aston Villa FC': 'Aston Villa',
    'Bournemouth': 'Bournemouth',
    'AFC Bournemouth': 'Bournemouth',
    'Brentford': 'Brentford',
    'Brentford FC': 'Brentford',
    'Brighton': 'Brighton',
    'Brighton & Hove Albion': 'Brighton',
    'Brighton & Hove Albion FC': 'Brighton',
    'Chelsea': 'Chelsea',
    'Chelsea FC': 'Chelsea',
    'Coventry': 'Coventry',
    'Coventry City': 'Coventry',
    'Coventry City FC': 'Coventry',
    'Crystal Palace': 'Crystal Palace',
    'Crystal Palace FC': 'Crystal Palace',
    'Everton': 'Everton',
    'Everton FC': 'Everton',
    'Fulham': 'Fulham',
    'Fulham FC': 'Fulham',
    'Hull': 'Hull',
    'Hull City': 'Hull',
    'Hull City AFC': 'Hull',
    'Ipswich': 'Ipswich',
    'Ipswich Town': 'Ipswich',
    'Ipswich Town FC': 'Ipswich',
    'Leeds': 'Leeds',
    'Leeds United': 'Leeds',
    'Leeds United FC': 'Leeds',
    'Liverpool': 'Liverpool',
    'Liverpool FC': 'Liverpool',
    'Man City': 'Man City',
    'Manchester City': 'Man City',
    'Manchester City FC': 'Man City',
    'Man United': 'Man United',
    'Man Utd': 'Man United',
    'Manchester United': 'Man United',
    'Manchester United FC': 'Man United',
    'Newcastle': 'Newcastle',
    'Newcastle United': 'Newcastle',
    'Newcastle United FC': 'Newcastle',
    'Nottingham Forest': 'Nott\'m Forest',
    'Nottingham Forest FC': 'Nott\'m Forest',
    'Nott\'m Forest': 'Nott\'m Forest',
    'Nottm Forest': 'Nott\'m Forest',
    'Sunderland': 'Sunderland',
    'Sunderland AFC': 'Sunderland',
    'Spurs': 'Tottenham',
    'Tottenham': 'Tottenham',
    'Tottenham Hotspur': 'Tottenham',
    'Tottenham Hotspur FC': 'Tottenham',
    'West Ham': 'West Ham',
    'West Ham United': 'West Ham',
    'West Ham United FC': 'West Ham',
    'Wolves': 'Wolves',
    'Wolverhampton Wanderers': 'Wolves',
    'Wolverhampton Wanderers FC': 'Wolves',
    'Leicester': 'Leicester',
    'Leicester City': 'Leicester',
    'Burnley': 'Burnley',
    'Burnley FC': 'Burnley',
    'Southampton': 'Southampton',
    'Southampton FC': 'Southampton',
    'Watford': 'Watford',
    'Watford FC': 'Watford',
    'Norwich': 'Norwich',
    'Norwich City': 'Norwich',
    'Sheffield United': 'Sheffield United',
    'Sheffield Utd': 'Sheffield United',
    'Luton': 'Luton',
    'Luton Town': 'Luton',
    'West Brom': 'West Brom',
    'West Bromwich Albion': 'West Brom'
}

def clean_team_name(name):
    """Clean name by stripping extra info and mapping to standard names."""
    name = name.strip()
    # Map if exists in predefined map
    if name in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[name]
    
    # Otherwise, clean programmatically
    clean_name = re.sub(r'\s+(FC|AFC|Club|Town|City|Hotspur|United|Utd)$', '', name, flags=re.IGNORECASE)
    clean_name = clean_name.strip()
    return TEAM_NAME_MAP.get(clean_name, clean_name)

def download_historical_data(start_year=15, end_year=25, raw_dir='data/raw/historical'):
    """
    Download E0.csv files from football-data.co.uk.
    e.g., 1516 corresponds to the 2015/2016 season.
    """
    os.makedirs(raw_dir, exist_ok=True)
    base_url = "https://www.football-data.co.uk/mmz4281"
    
    all_seasons = []
    
    for y in range(start_year, end_year + 1):
        season_code = f"{y:02d}{y+1:02d}"
        url = f"{base_url}/{season_code}/E0.csv"
        dest_path = os.path.join(raw_dir, f"E0_{season_code}.csv")
        
        print(f"Downloading historical results for season {2000+y}/{2000+y+1} from {url}...")
        
        success = False
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=15)
                if response.status_code == 200:
                    with open(dest_path, 'wb') as f:
                        f.write(response.content)
                    success = True
                    print(f"Saved to {dest_path}")
                    break
                else:
                    print(f"HTTP Status {response.status_code} for URL {url}")
            except Exception as e:
                print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(2)
            
        if success:
            try:
                # Read CSV and add Season info
                df = pd.read_csv(dest_path, on_bad_lines='skip')
                # Filter out blank rows
                df = df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
                df['Season'] = f"20{y:02d}-20{y+1:02d}"
                all_seasons.append(df)
            except Exception as e:
                print(f"Error loading {dest_path}: {e}")
        else:
            print(f"Failed to download data for season code {season_code}")
            
    if all_seasons:
        merged_df = pd.concat(all_seasons, ignore_index=True)
        # Select important columns to keep the dataset clean
        cols_to_keep = [
            'Season', 'Date', 'HomeTeam', 'AwayTeam', 
            'FTHG', 'FTAG', 'FTR', 'HTHG', 'HTAG', 'HTR', 
            'HS', 'AS', 'HST', 'AST', 'HF', 'AF', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR'
        ]
        # Keep columns that are actually present
        available_cols = [c for c in cols_to_keep if c in merged_df.columns]
        merged_df = merged_df[available_cols]
        
        # Clean team names in historical dataset
        merged_df['HomeTeam'] = merged_df['HomeTeam'].apply(clean_team_name)
        merged_df['AwayTeam'] = merged_df['AwayTeam'].apply(clean_team_name)
        
        os.makedirs('data/processed', exist_ok=True)
        processed_path = 'data/processed/historical_results.csv'
        merged_df.to_csv(processed_path, index=False)
        print(f"Merged historical results saved to {processed_path}. Total matches: {len(merged_df)}")
        return merged_df
    else:
        print("No historical data was successfully downloaded.")
        return None

def download_and_parse_fixtures(raw_dir='data/raw'):
    """
    Download 2026/27 fixtures from the ICS feed and parse them.
    """
    os.makedirs(raw_dir, exist_ok=True)
    url = "https://ics.fixtur.es/v2/league/premier-league.ics"
    dest_path = os.path.join(raw_dir, "premier-league.ics")
    
    print(f"Downloading 2026/27 EPL fixtures from {url}...")
    success = False
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=20)
            if response.status_code == 200:
                with open(dest_path, 'wb') as f:
                    f.write(response.content)
                success = True
                print(f"Fixtures ICS saved to {dest_path}")
                break
        except Exception as e:
            print(f"Attempt {attempt+1} failed to download fixtures: {e}")
        time.sleep(2)
        
    if not success:
        print("Failed to download fixtures. Cannot proceed with parsing.")
        return None
        
    # Parse the ICS file
    print("Parsing ICS file for 2026/27 fixtures...")
    fixtures = []
    
    with open(dest_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    # Find all VEVENT blocks
    vevents = re.findall(r'BEGIN:VEVENT.*?END:VEVENT', content, re.DOTALL)
    print(f"Found {len(vevents)} total historical/upcoming event blocks in the ICS.")
    
    for event in vevents:
        # Extract DTSTART, SUMMARY, etc.
        dtstart_match = re.search(r'DTSTART:(\d{8}T\d{6}Z)', event)
        summary_match = re.search(r'SUMMARY:(.*?)\r?\n', event)
        
        if not dtstart_match or not summary_match:
            continue
            
        dtstart = dtstart_match.group(1)
        summary = summary_match.group(1)
        
        # Check if fixture date is in the 2026/27 season (Aug 2026 - May 2027)
        # Dates are in UTC: YYYYMMDDThhmmssZ
        date_str = dtstart[:8] # YYYYMMDD
        
        if '20260801' <= date_str <= '20270601':
            # Parse Summary: "HomeTeam - AwayTeam" or "HomeTeam - AwayTeam (Score)"
            summary_clean = summary.strip()
            # Match "Home - Away (score)" or "Home - Away"
            # Some SUMMARY lines span multiple lines (unlikely for SUMMARY, but let's clean up)
            match = re.match(r'^(.*?)\s+-\s+(.*?)(?:\s+\((\d+-\d+)\))?$', summary_clean)
            if match:
                home_raw, away_raw = match.group(1), match.group(2)
                home = clean_team_name(home_raw)
                away = clean_team_name(away_raw)
                
                # Parse date object
                date_obj = pd.to_datetime(date_str, format='%Y%m%d')
                
                fixtures.append({
                    'Date': date_obj.strftime('%Y-%m-%d'),
                    'HomeTeam': home,
                    'AwayTeam': away,
                    'Summary': summary_clean
                })
                
    fixtures_df = pd.DataFrame(fixtures)
    if not fixtures_df.empty:
        # Sort by date
        fixtures_df = fixtures_df.sort_values('Date').reset_index(drop=True)
        fixtures_csv_path = os.path.join(raw_dir, "fixtures_raw.csv")
        fixtures_df.to_csv(fixtures_csv_path, index=False)
        print(f"Saved {len(fixtures_df)} fixtures for 2026/27 season to {fixtures_csv_path}")
        return fixtures_df
    else:
        print("Warning: No fixtures found for 2026/27 season. Generating mock/fallback fixture list.")
        return generate_mock_fixtures(raw_dir)

def generate_mock_fixtures(raw_dir='data/raw'):
    """Fallback generator to ensure the pipeline runs even if ICS parsing yields 0 fixtures."""
    # List of 20 teams for 2026/27
    teams = [
        'Arsenal', 'Aston Villa', 'Bournemouth', 'Brentford', 'Brighton', 'Chelsea',
        'Coventry', 'Crystal Palace', 'Everton', 'Fulham', 'Hull', 'Ipswich',
        'Leeds', 'Liverpool', 'Man City', 'Man United', 'Newcastle', 'Nott\'m Forest',
        'Sunderland', 'Tottenham'
    ]
    fixtures = []
    # Simple double round-robin generator
    # We will generate 380 games spread over dates from Aug 21, 2026 to May 30, 2027
    match_idx = 0
    start_date = pd.to_datetime('2026-08-21')
    
    # Simple fixture generation logic: Home vs Away
    for i, t1 in enumerate(teams):
        for j, t2 in enumerate(teams):
            if i != j:
                # Distribute matches over the weeks (38 matchdays, 10 matches each)
                matchday = match_idx // 10
                match_date = start_date + pd.Timedelta(weeks=matchday)
                # Adjust day of week slightly to look natural (Fri, Sat, Sun, Mon)
                day_offset = (match_idx % 4) - 1 # offset by -1, 0, 1, 2 days
                match_date = match_date + pd.Timedelta(days=day_offset)
                
                fixtures.append({
                    'Date': match_date.strftime('%Y-%m-%d'),
                    'HomeTeam': t1,
                    'AwayTeam': t2,
                    'Summary': f"{t1} - {t2}"
                })
                match_idx += 1
                
    fixtures_df = pd.DataFrame(fixtures)
    fixtures_df = fixtures_df.sort_values('Date').reset_index(drop=True)
    fixtures_csv_path = os.path.join(raw_dir, "fixtures_raw.csv")
    fixtures_df.to_csv(fixtures_csv_path, index=False)
    print(f"Generated {len(fixtures_df)} fallback fixtures and saved to {fixtures_csv_path}")
    return fixtures_df

def save_transfers(raw_dir='data/raw'):
    """Save comprehensive transfer activity (signings and departures) for the 2026/27 EPL season."""
    os.makedirs(raw_dir, exist_ok=True)
    transfers = [
        # Arsenal
        {'Team': 'Arsenal', 'Player': 'Riccardo Calafiori', 'TransferType': 'In', 'OtherClub': 'Bologna', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Arsenal', 'Player': 'Cristhian Mosquera', 'TransferType': 'In', 'OtherClub': 'Valencia', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Arsenal', 'Player': 'Piero Hincapie', 'TransferType': 'In', 'OtherClub': 'Bayer Leverkusen', 'Fee_M_Euros': 50.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Arsenal', 'Player': 'Ezri Konsa', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Arsenal', 'Player': 'Mikel Merino', 'TransferType': 'In', 'OtherClub': 'Real Sociedad', 'Fee_M_Euros': 32.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Arsenal', 'Player': 'Eberechi Eze', 'TransferType': 'In', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 60.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Arsenal', 'Player': 'Martin Zubimendi', 'TransferType': 'In', 'OtherClub': 'Real Sociedad', 'Fee_M_Euros': 60.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Arsenal', 'Player': 'Bruno Guimaraes', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 85.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Arsenal', 'Player': 'Max Dowman', 'TransferType': 'In', 'OtherClub': 'Arsenal Academy', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.06},
        {'Team': 'Arsenal', 'Player': 'Viktor Gyokeres', 'TransferType': 'In', 'OtherClub': 'Sporting CP', 'Fee_M_Euros': 75.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Arsenal', 'Player': 'Christos Tzolis', 'TransferType': 'In', 'OtherClub': 'Club Brugge', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Arsenal', 'Player': 'Noni Madueke', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Arsenal', 'Player': 'Kepa Arrizabalaga', 'TransferType': 'In', 'OtherClub': 'Bournemouth / Chelsea', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Illan Meslier', 'TransferType': 'In', 'OtherClub': 'Leeds', 'Fee_M_Euros': 15.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Thomas Partey', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Arsenal', 'Player': 'Jorginho', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 10.0, 'Position': 'Midfielder', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Raheem Sterling', 'TransferType': 'Out', 'OtherClub': 'Chelsea (Loan Return)', 'Fee_M_Euros': 0.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Arsenal', 'Player': 'Gabriel Jesus', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Arsenal', 'Player': 'Leandro Trossard', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Arsenal', 'Player': 'Gabriel Martinelli', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Arsenal', 'Player': 'Emile Smith Rowe', 'TransferType': 'Out', 'OtherClub': 'Fulham', 'Fee_M_Euros': 34.0, 'Position': 'Midfielder', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Eddie Nketiah', 'TransferType': 'Out', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Aaron Ramsdale', 'TransferType': 'Out', 'OtherClub': 'Southampton', 'Fee_M_Euros': 21.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Arsenal', 'Player': 'Fabio Vieira', 'TransferType': 'Out', 'OtherClub': 'Porto (Loan)', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.06},
        {'Team': 'Arsenal', 'Player': 'Reiss Nelson', 'TransferType': 'Out', 'OtherClub': 'Fulham (Loan)', 'Fee_M_Euros': 0.0, 'Position': 'Forward', 'Importance': 0.06},
        {'Team': 'Arsenal', 'Player': 'Albert Sambi Lokonga', 'TransferType': 'Out', 'OtherClub': 'Sevilla (Loan)', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.05},
        {'Team': 'Arsenal', 'Player': 'Mohamed Elneny', 'TransferType': 'Out', 'OtherClub': 'Al Jazira (Free)', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.04},

        # Man City
        {'Team': 'Man City', 'Player': 'Gianluigi Donnarumma', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 60.0, 'Position': 'Goalkeeper', 'Importance': 0.16},
        {'Team': 'Man City', 'Player': 'James Trafford', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 20.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Man City', 'Player': 'Marc Guéhi', 'TransferType': 'In', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 70.0, 'Position': 'Defender', 'Importance': 0.15},
        {'Team': 'Man City', 'Player': 'Abdukodir Khusanov', 'TransferType': 'In', 'OtherClub': 'Lens', 'Fee_M_Euros': 35.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Man City', 'Player': 'Rayan Aït-Nouri', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Man City', 'Player': 'Vitor Reis', 'TransferType': 'In', 'OtherClub': 'Palmeiras', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Man City', 'Player': 'Tijjani Reijnders', 'TransferType': 'In', 'OtherClub': 'AC Milan', 'Fee_M_Euros': 55.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Man City', 'Player': 'Nico González', 'TransferType': 'In', 'OtherClub': 'Porto', 'Fee_M_Euros': 40.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Man City', 'Player': 'Enzo Fernández', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 110.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Man City', 'Player': 'Elliot Anderson', 'TransferType': 'In', 'OtherClub': 'Nott\'m Forest', 'Fee_M_Euros': 45.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Man City', 'Player': 'Savinho', 'TransferType': 'In', 'OtherClub': 'Troyes', 'Fee_M_Euros': 40.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Man City', 'Player': 'Rayan Cherki', 'TransferType': 'In', 'OtherClub': 'Lyon', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Man City', 'Player': 'Iliman Ndiaye', 'TransferType': 'In', 'OtherClub': 'Everton', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Man City', 'Player': 'Rodri', 'TransferType': 'Out', 'OtherClub': 'Barcelona', 'Fee_M_Euros': 90.0, 'Position': 'Midfielder', 'Importance': 0.18},
        {'Team': 'Man City', 'Player': 'Ederson', 'TransferType': 'Out', 'OtherClub': 'Al-Ittihad', 'Fee_M_Euros': 40.0, 'Position': 'Goalkeeper', 'Importance': 0.15},
        {'Team': 'Man City', 'Player': 'Julian Alvarez', 'TransferType': 'Out', 'OtherClub': 'Atletico Madrid', 'Fee_M_Euros': 75.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Man City', 'Player': 'Jack Grealish', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Man City', 'Player': 'Kevin De Bruyne', 'TransferType': 'Out', 'OtherClub': 'San Diego FC', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Man City', 'Player': 'Matheus Nunes', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Man City', 'Player': 'Joao Cancelo', 'TransferType': 'Out', 'OtherClub': 'Al-Hilal', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.10},

        # Liverpool
        {'Team': 'Liverpool', 'Player': 'Giorgi Mamardashvili', 'TransferType': 'In', 'OtherClub': 'Valencia', 'Fee_M_Euros': 35.0, 'Position': 'Goalkeeper', 'Importance': 0.13},
        {'Team': 'Liverpool', 'Player': 'Freddie Woodman', 'TransferType': 'In', 'OtherClub': 'Preston', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Liverpool', 'Player': 'Ronald Araújo', 'TransferType': 'In', 'OtherClub': 'Barcelona', 'Fee_M_Euros': 70.0, 'Position': 'Defender', 'Importance': 0.15},
        {'Team': 'Liverpool', 'Player': 'Jeremie Frimpong', 'TransferType': 'In', 'OtherClub': 'Bayer Leverkusen', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Liverpool', 'Player': 'Milos Kerkez', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 40.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Liverpool', 'Player': 'Giovanni Leoni', 'TransferType': 'In', 'OtherClub': 'Sampdoria', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.09},
        {'Team': 'Liverpool', 'Player': 'Jeremy Jacquet', 'TransferType': 'In', 'OtherClub': 'Rennes', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.08},
        {'Team': 'Liverpool', 'Player': 'Florian Wirtz', 'TransferType': 'In', 'OtherClub': 'Bayer Leverkusen', 'Fee_M_Euros': 120.0, 'Position': 'Midfielder', 'Importance': 0.18},
        {'Team': 'Liverpool', 'Player': 'Alexander Isak', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 130.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Liverpool', 'Player': 'Hugo Ekitike', 'TransferType': 'In', 'OtherClub': 'Eintracht Frankfurt', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Liverpool', 'Player': 'Bradley Barcola', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Liverpool', 'Player': 'Federico Chiesa', 'TransferType': 'In', 'OtherClub': 'Juventus', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Liverpool', 'Player': 'Victor Muñoz', 'TransferType': 'In', 'OtherClub': 'Real Madrid', 'Fee_M_Euros': 10.0, 'Position': 'Forward', 'Importance': 0.08},
        {'Team': 'Liverpool', 'Player': 'Mohamed Salah', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 80.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Liverpool', 'Player': 'Darwin Núñez', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Liverpool', 'Player': 'Luis Díaz', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 70.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Liverpool', 'Player': 'Diogo Jota', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Liverpool', 'Player': 'Trent Alexander-Arnold', 'TransferType': 'Out', 'OtherClub': 'Real Madrid', 'Fee_M_Euros': 0.0, 'Position': 'Defender', 'Importance': 0.16},
        {'Team': 'Liverpool', 'Player': 'Ibrahima Konaté', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 50.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Liverpool', 'Player': 'Andy Robertson', 'TransferType': 'Out', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Liverpool', 'Player': 'Harvey Elliott', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Liverpool', 'Player': 'Curtis Jones', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Liverpool', 'Player': 'Fabio Carvalho', 'TransferType': 'Out', 'OtherClub': 'Brentford', 'Fee_M_Euros': 27.0, 'Position': 'Midfielder', 'Importance': 0.07},
        {'Team': 'Liverpool', 'Player': 'Sepp van den Berg', 'TransferType': 'Out', 'OtherClub': 'Brentford', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.07},

        # Chelsea
        {'Team': 'Chelsea', 'Player': 'Emiliano Martínez', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 40.0, 'Position': 'Goalkeeper', 'Importance': 0.14},
        {'Team': 'Chelsea', 'Player': 'Mike Penders', 'TransferType': 'In', 'OtherClub': 'Genk', 'Fee_M_Euros': 20.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Chelsea', 'Player': 'Maxence Lacroix', 'TransferType': 'In', 'OtherClub': 'Wolfsburg', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Chelsea', 'Player': 'Aaron Anselmino', 'TransferType': 'In', 'OtherClub': 'Boca Juniors', 'Fee_M_Euros': 18.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Chelsea', 'Player': 'Mamadou Sarr', 'TransferType': 'In', 'OtherClub': 'Strasbourg', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.08},
        {'Team': 'Chelsea', 'Player': 'Jorrel Hato', 'TransferType': 'In', 'OtherClub': 'Ajax', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Chelsea', 'Player': 'Pep Chavarría', 'TransferType': 'In', 'OtherClub': 'Rayo Vallecano', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.08},
        {'Team': 'Chelsea', 'Player': 'João Neves', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 70.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Jordan Henderson', 'TransferType': 'In', 'OtherClub': 'Ajax', 'Fee_M_Euros': 5.0, 'Position': 'Midfielder', 'Importance': 0.08},
        {'Team': 'Chelsea', 'Player': 'Andrey Santos', 'TransferType': 'In', 'OtherClub': 'Strasbourg', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Chelsea', 'Player': 'Reggie Watson', 'TransferType': 'In', 'OtherClub': 'Chelsea Academy', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.05},
        {'Team': 'Chelsea', 'Player': 'João Pedro', 'TransferType': 'In', 'OtherClub': 'Brighton', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Liam Delap', 'TransferType': 'In', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Chelsea', 'Player': 'Estêvão', 'TransferType': 'In', 'OtherClub': 'Palmeiras', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Alejandro Garnacho', 'TransferType': 'In', 'OtherClub': 'Man United', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Morgan Rogers', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Chelsea', 'Player': 'Jamie Gittens', 'TransferType': 'In', 'OtherClub': 'Borussia Dortmund', 'Fee_M_Euros': 55.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Chelsea', 'Player': 'Pedro Neto', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Joao Felix', 'TransferType': 'In', 'OtherClub': 'Atletico Madrid', 'Fee_M_Euros': 52.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Chelsea', 'Player': 'Enzo Fernández', 'TransferType': 'Out', 'OtherClub': 'Man City', 'Fee_M_Euros': 110.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Chelsea', 'Player': 'Noni Madueke', 'TransferType': 'Out', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Chelsea', 'Player': 'Conor Gallagher', 'TransferType': 'Out', 'OtherClub': 'Atletico Madrid', 'Fee_M_Euros': 42.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Chelsea', 'Player': 'Ian Maatsen', 'TransferType': 'Out', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 44.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Chelsea', 'Player': 'Romelu Lukaku', 'TransferType': 'Out', 'OtherClub': 'Napoli', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Chelsea', 'Player': 'Kepa Arrizabalaga', 'TransferType': 'Out', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Chelsea', 'Player': 'Omari Hutchinson', 'TransferType': 'Out', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 23.5, 'Position': 'Forward', 'Importance': 0.10},

        # Man United
        {'Team': 'Man United', 'Player': 'Senne Lammens', 'TransferType': 'In', 'OtherClub': 'Antwerp', 'Fee_M_Euros': 20.0, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Man United', 'Player': 'Karl Darlow', 'TransferType': 'In', 'OtherClub': 'Leeds', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Man United', 'Player': 'Patrick Dorgu', 'TransferType': 'In', 'OtherClub': 'Lecce', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Man United', 'Player': 'Leny Yoro', 'TransferType': 'In', 'OtherClub': 'Lille', 'Fee_M_Euros': 62.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Man United', 'Player': 'Matthijs de Ligt', 'TransferType': 'In', 'OtherClub': 'Bayern Munich', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Man United', 'Player': 'Carlos Baleba', 'TransferType': 'In', 'OtherClub': 'Brighton', 'Fee_M_Euros': 65.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Man United', 'Player': 'Andrey Santos', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 35.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Man United', 'Player': 'Youri Tielemans', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 40.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Man United', 'Player': 'Manuel Ugarte', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 50.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Man United', 'Player': 'Bryan Mbeumo', 'TransferType': 'In', 'OtherClub': 'Brentford', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Man United', 'Player': 'Matheus Cunha', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 70.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Man United', 'Player': 'Benjamin Šeško', 'TransferType': 'In', 'OtherClub': 'RB Leipzig', 'Fee_M_Euros': 75.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Man United', 'Player': 'Joshua Zirkzee', 'TransferType': 'In', 'OtherClub': 'Bologna', 'Fee_M_Euros': 42.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Man United', 'Player': 'Alejandro Garnacho', 'TransferType': 'Out', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Man United', 'Player': 'Rasmus Højlund', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Man United', 'Player': 'Antony', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Man United', 'Player': 'Casemiro', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 20.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Man United', 'Player': 'Christian Eriksen', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.08},
        {'Team': 'Man United', 'Player': 'Scott McTominay', 'TransferType': 'Out', 'OtherClub': 'Napoli', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Man United', 'Player': 'Aaron Wan-Bissaka', 'TransferType': 'Out', 'OtherClub': 'West Ham', 'Fee_M_Euros': 17.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Man United', 'Player': 'André Onana', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Goalkeeper', 'Importance': 0.14},

        # Tottenham
        {'Team': 'Tottenham', 'Player': 'Antonín Kinský', 'TransferType': 'In', 'OtherClub': 'Slavia Prague', 'Fee_M_Euros': 15.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Tottenham', 'Player': 'Martin Dúbravka', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Tottenham', 'Player': 'Andy Robertson', 'TransferType': 'In', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Tottenham', 'Player': 'Tosin Adarabioyo', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Tottenham', 'Player': 'Marcos Senesi', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Jan Paul van Hecke', 'TransferType': 'In', 'OtherClub': 'Brighton', 'Fee_M_Euros': 35.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Tottenham', 'Player': 'Sandro Tonali', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 70.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Tottenham', 'Player': 'Conor Gallagher', 'TransferType': 'In', 'OtherClub': 'Atletico Madrid', 'Fee_M_Euros': 45.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Tottenham', 'Player': 'Mateus Fernandes', 'TransferType': 'In', 'OtherClub': 'Southampton', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Xavi Simons', 'TransferType': 'In', 'OtherClub': 'RB Leipzig', 'Fee_M_Euros': 80.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Tottenham', 'Player': 'Sávio', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Tottenham', 'Player': 'Dominic Solanke', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Tottenham', 'Player': 'Mohammed Kudus', 'TransferType': 'In', 'OtherClub': 'West Ham', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Tottenham', 'Player': 'Omar Marmoush', 'TransferType': 'In', 'OtherClub': 'Eintracht Frankfurt', 'Fee_M_Euros': 55.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Tottenham', 'Player': 'Mykhailo Mudryk', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 40.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Wilson Odobert', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Tottenham', 'Player': 'Son Heung-min', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 40.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Tottenham', 'Player': 'Guglielmo Vicario', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Goalkeeper', 'Importance': 0.14},
        {'Team': 'Tottenham', 'Player': 'Cristian Romero', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 60.0, 'Position': 'Defender', 'Importance': 0.15},
        {'Team': 'Tottenham', 'Player': 'Yves Bissouma', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 25.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Pape Matar Sarr', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Brennan Johnson', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Tottenham', 'Player': 'Richarlison', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Tottenham', 'Player': 'Oliver Skipp', 'TransferType': 'Out', 'OtherClub': 'Leicester', 'Fee_M_Euros': 23.0, 'Position': 'Midfielder', 'Importance': 0.08},
        {'Team': 'Tottenham', 'Player': 'Emerson Royal', 'TransferType': 'Out', 'OtherClub': 'AC Milan', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.08},
        {'Team': 'Tottenham', 'Player': 'Joe Rodon', 'TransferType': 'Out', 'OtherClub': 'Leeds', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.08},

        # Aston Villa
        {'Team': 'Aston Villa', 'Player': 'Amadou Onana', 'TransferType': 'In', 'OtherClub': 'Everton', 'Fee_M_Euros': 59.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Aston Villa', 'Player': 'Ian Maatsen', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 44.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Aston Villa', 'Player': 'Marco Bizot', 'TransferType': 'In', 'OtherClub': 'Brest', 'Fee_M_Euros': 12.0, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Aston Villa', 'Player': 'Zion Suzuki', 'TransferType': 'In', 'OtherClub': 'Parma', 'Fee_M_Euros': 15.0, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Aston Villa', 'Player': 'Victor Lindelöf', 'TransferType': 'In', 'OtherClub': 'Man United', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Aston Villa', 'Player': 'Aaron Wan-Bissaka', 'TransferType': 'In', 'OtherClub': 'West Ham', 'Fee_M_Euros': 18.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Aston Villa', 'Player': 'Taylor Harwood-Bellis', 'TransferType': 'In', 'OtherClub': 'Southampton', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Aston Villa', 'Player': 'Matteo Ruggeri', 'TransferType': 'In', 'OtherClub': 'Atalanta', 'Fee_M_Euros': 22.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Aston Villa', 'Player': 'Leon Goretzka', 'TransferType': 'In', 'OtherClub': 'Bayern Munich', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Aston Villa', 'Player': 'João Gomes', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 35.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Aston Villa', 'Player': 'Ross Barkley', 'TransferType': 'In', 'OtherClub': 'Luton', 'Fee_M_Euros': 5.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Aston Villa', 'Player': 'Nicolas Jackson', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 55.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Aston Villa', 'Player': 'Alejandro Garnacho', 'TransferType': 'In', 'OtherClub': 'Man United', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Aston Villa', 'Player': 'Tammy Abraham', 'TransferType': 'In', 'OtherClub': 'Roma', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Aston Villa', 'Player': 'Ezri Konsa', 'TransferType': 'Out', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 45.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Aston Villa', 'Player': 'Emiliano Martínez', 'TransferType': 'Out', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 40.0, 'Position': 'Goalkeeper', 'Importance': 0.15},
        {'Team': 'Aston Villa', 'Player': 'Morgan Rogers', 'TransferType': 'Out', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Aston Villa', 'Player': 'Douglas Luiz', 'TransferType': 'Out', 'OtherClub': 'Juventus', 'Fee_M_Euros': 50.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Aston Villa', 'Player': 'Moussa Diaby', 'TransferType': 'Out', 'OtherClub': 'Al-Ittihad', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Aston Villa', 'Player': 'Ollie Watkins', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.18},

        # Newcastle
        {'Team': 'Newcastle', 'Player': 'Lewis Hall', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 33.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Newcastle', 'Player': 'William Osula', 'TransferType': 'In', 'OtherClub': 'Sheffield United', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.08},
        {'Team': 'Newcastle', 'Player': 'Lukas Hornicek', 'TransferType': 'In', 'OtherClub': 'Braga', 'Fee_M_Euros': 8.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Newcastle', 'Player': 'Amar Dedić', 'TransferType': 'In', 'OtherClub': 'Salzburg', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Newcastle', 'Player': 'Malick Thiaw', 'TransferType': 'In', 'OtherClub': 'AC Milan', 'Fee_M_Euros': 35.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Newcastle', 'Player': 'Nicolás González', 'TransferType': 'In', 'OtherClub': 'Fiorentina', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Newcastle', 'Player': 'Jacob Ramsey', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 38.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Newcastle', 'Player': 'Anthony Elanga', 'TransferType': 'In', 'OtherClub': 'Nott\'m Forest', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Newcastle', 'Player': 'Yoane Wissa', 'TransferType': 'In', 'OtherClub': 'Brentford', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Newcastle', 'Player': 'Alexander Isak', 'TransferType': 'Out', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 130.0, 'Position': 'Forward', 'Importance': 0.20},
        {'Team': 'Newcastle', 'Player': 'Sandro Tonali', 'TransferType': 'Out', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 65.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Newcastle', 'Player': 'Elliot Anderson', 'TransferType': 'Out', 'OtherClub': 'Nott\'m Forest', 'Fee_M_Euros': 41.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Newcastle', 'Player': 'Yankuba Minteh', 'TransferType': 'Out', 'OtherClub': 'Brighton', 'Fee_M_Euros': 38.0, 'Position': 'Forward', 'Importance': 0.10},

        # Brighton
        {'Team': 'Brighton', 'Player': 'Georginio Rutter', 'TransferType': 'In', 'OtherClub': 'Leeds', 'Fee_M_Euros': 47.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Brighton', 'Player': 'Yankuba Minteh', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 38.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Brighton', 'Player': 'Mats Wieffer', 'TransferType': 'In', 'OtherClub': 'Feyenoord', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Brighton', 'Player': 'Ferdi Kadioglu', 'TransferType': 'In', 'OtherClub': 'Fenerbahce', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Brighton', 'Player': 'Matt O\'Riley', 'TransferType': 'In', 'OtherClub': 'Celtic', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Brighton', 'Player': 'Brajan Gruda', 'TransferType': 'In', 'OtherClub': 'Mainz 05', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Brighton', 'Player': 'Olivier Boscagli', 'TransferType': 'In', 'OtherClub': 'PSV', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brighton', 'Player': 'Maxim De Cuyper', 'TransferType': 'In', 'OtherClub': 'Club Brugge', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brighton', 'Player': 'Diego Coppola', 'TransferType': 'In', 'OtherClub': 'Hellas Verona', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Brighton', 'Player': 'Luka Vušković', 'TransferType': 'In', 'OtherClub': 'Spurs / Hajduk', 'Fee_M_Euros': 14.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Brighton', 'Player': 'Diego Gómez', 'TransferType': 'In', 'OtherClub': 'Inter Miami', 'Fee_M_Euros': 14.0, 'Position': 'Midfielder', 'Importance': 0.11},
        {'Team': 'Brighton', 'Player': 'Charalampos Kostoulas', 'TransferType': 'In', 'OtherClub': 'Olympiacos', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Brighton', 'Player': 'Stefanos Tzimas', 'TransferType': 'In', 'OtherClub': 'PAOK', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.10},
        {'Team': 'Brighton', 'Player': 'Joao Pedro', 'TransferType': 'Out', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 60.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Brighton', 'Player': 'Deniz Undav', 'TransferType': 'Out', 'OtherClub': 'Stuttgart', 'Fee_M_Euros': 27.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Brighton', 'Player': 'Billy Gilmour', 'TransferType': 'Out', 'OtherClub': 'Napoli', 'Fee_M_Euros': 14.0, 'Position': 'Midfielder', 'Importance': 0.11},

        # Fulham
        {'Team': 'Fulham', 'Player': 'Benjamin Lecomte', 'TransferType': 'In', 'OtherClub': 'Montpellier', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Fulham', 'Player': 'Joachim Andersen', 'TransferType': 'In', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Fulham', 'Player': 'Jorge Cuenca', 'TransferType': 'In', 'OtherClub': 'Villarreal', 'Fee_M_Euros': 6.7, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Fulham', 'Player': 'Sander Berge', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 23.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Fulham', 'Player': 'Shea Charles', 'TransferType': 'In', 'OtherClub': 'Southampton', 'Fee_M_Euros': 12.0, 'Position': 'Midfielder', 'Importance': 0.11},
        {'Team': 'Fulham', 'Player': 'Hugo Larsson', 'TransferType': 'In', 'OtherClub': 'Eintracht Frankfurt', 'Fee_M_Euros': 25.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Fulham', 'Player': 'Emile Smith Rowe', 'TransferType': 'In', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 34.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Fulham', 'Player': 'Ryan Sessegnon', 'TransferType': 'In', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.11},
        {'Team': 'Fulham', 'Player': 'Gonzalo García', 'TransferType': 'In', 'OtherClub': 'Real Madrid', 'Fee_M_Euros': 10.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Fulham', 'Player': 'Kevin', 'TransferType': 'In', 'OtherClub': 'Shakhtar', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Fulham', 'Player': 'Oscar Bobb', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Fulham', 'Player': 'Joao Palhinha', 'TransferType': 'Out', 'OtherClub': 'Bayern Munich', 'Fee_M_Euros': 51.0, 'Position': 'Midfielder', 'Importance': 0.18},
        {'Team': 'Fulham', 'Player': 'Tosin Adarabioyo', 'TransferType': 'Out', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 0.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Fulham', 'Player': 'Harry Wilson', 'TransferType': 'Out', 'OtherClub': 'Leeds', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Fulham', 'Player': 'Issa Diop', 'TransferType': 'Out', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.12},

        # Bournemouth
        {'Team': 'Bournemouth', 'Player': 'Djordje Petrović', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 25.0, 'Position': 'Goalkeeper', 'Importance': 0.13},
        {'Team': 'Bournemouth', 'Player': 'Michele Di Gregorio', 'TransferType': 'In', 'OtherClub': 'Juventus', 'Fee_M_Euros': 18.0, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Bournemouth', 'Player': 'Fraser Forster', 'TransferType': 'In', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 3.0, 'Position': 'Goalkeeper', 'Importance': 0.08},
        {'Team': 'Bournemouth', 'Player': 'Bafodé Diakité', 'TransferType': 'In', 'OtherClub': 'Lille', 'Fee_M_Euros': 22.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Bournemouth', 'Player': 'António Tavares', 'TransferType': 'In', 'OtherClub': 'Transferred', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.09},
        {'Team': 'Bournemouth', 'Player': 'Juan Luis Sánchez', 'TransferType': 'In', 'OtherClub': 'Transferred', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Bournemouth', 'Player': 'Adrien Truffert', 'TransferType': 'In', 'OtherClub': 'Rennes', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Bournemouth', 'Player': 'Amine Adli', 'TransferType': 'In', 'OtherClub': 'Bayer Leverkusen', 'Fee_M_Euros': 30.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Bournemouth', 'Player': 'Álvaro Rodríguez', 'TransferType': 'In', 'OtherClub': 'Real Madrid', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Bournemouth', 'Player': 'Evanilson', 'TransferType': 'In', 'OtherClub': 'FC Porto', 'Fee_M_Euros': 47.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Bournemouth', 'Player': 'Julian Araujo', 'TransferType': 'In', 'OtherClub': 'Barcelona', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Bournemouth', 'Player': 'Dominic Solanke', 'TransferType': 'Out', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Bournemouth', 'Player': 'Milos Kerkez', 'TransferType': 'Out', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 40.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Bournemouth', 'Player': 'Marcos Senesi', 'TransferType': 'Out', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Bournemouth', 'Player': 'Lloyd Kelly', 'TransferType': 'Out', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 0.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Bournemouth', 'Player': 'Dean Huijsen', 'TransferType': 'Out', 'OtherClub': 'Transferred', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.11},

        # Brentford
        # Goalkeepers
        {'Team': 'Brentford', 'Player': 'Caoimhín Kelleher', 'TransferType': 'In', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 18.0, 'Position': 'Goalkeeper', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Hákon Valdimarsson', 'TransferType': 'In', 'OtherClub': 'Elfsborg', 'Fee_M_Euros': 3.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Brentford', 'Player': 'Ellery Balcombe', 'TransferType': 'In', 'OtherClub': 'Brentford Academy', 'Fee_M_Euros': 0.0, 'Position': 'Goalkeeper', 'Importance': 0.08},

        # Defenders
        {'Team': 'Brentford', 'Player': 'Aaron Hickey', 'TransferType': 'In', 'OtherClub': 'Bologna', 'Fee_M_Euros': 16.5, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Rico Henry', 'TransferType': 'In', 'OtherClub': 'Walsall', 'Fee_M_Euros': 1.8, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Sepp van den Berg', 'TransferType': 'In', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Ethan Pinnock', 'TransferType': 'In', 'OtherClub': 'Barnsley', 'Fee_M_Euros': 3.3, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Kristoffer Ajer', 'TransferType': 'In', 'OtherClub': 'Celtic', 'Fee_M_Euros': 15.7, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Nathan Collins', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 26.8, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Brentford', 'Player': 'El Hadji Malick Diouf', 'TransferType': 'In', 'OtherClub': 'Slavia Prague', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Brentford', 'Player': 'Michael Kayode', 'TransferType': 'In', 'OtherClub': 'Fiorentina', 'Fee_M_Euros': 18.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Ji-soo Kim', 'TransferType': 'In', 'OtherClub': 'Seongnam', 'Fee_M_Euros': 0.7, 'Position': 'Defender', 'Importance': 0.09},
        {'Team': 'Brentford', 'Player': 'Jannik Schuster', 'TransferType': 'In', 'OtherClub': 'RB Salzburg', 'Fee_M_Euros': 2.0, 'Position': 'Defender', 'Importance': 0.08},
        {'Team': 'Brentford', 'Player': 'Benjamin Fredrick', 'TransferType': 'In', 'OtherClub': 'Simoiben', 'Fee_M_Euros': 0.5, 'Position': 'Defender', 'Importance': 0.08},

        # Midfielders
        {'Team': 'Brentford', 'Player': 'Yehor Yarmoliuk', 'TransferType': 'In', 'OtherClub': 'Dnipro-1', 'Fee_M_Euros': 1.5, 'Position': 'Midfielder', 'Importance': 0.11},
        {'Team': 'Brentford', 'Player': 'Mathias Jensen', 'TransferType': 'In', 'OtherClub': 'Celta Vigo', 'Fee_M_Euros': 3.8, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Josh Dasilva', 'TransferType': 'In', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Brentford', 'Player': 'Fabio Carvalho', 'TransferType': 'In', 'OtherClub': 'Liverpool', 'Fee_M_Euros': 27.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Brentford', 'Player': 'Antoni Milambo', 'TransferType': 'In', 'OtherClub': 'Feyenoord', 'Fee_M_Euros': 18.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Mamadou Sangaré', 'TransferType': 'In', 'OtherClub': 'Rapid Wien', 'Fee_M_Euros': 10.0, 'Position': 'Midfielder', 'Importance': 0.10},
        {'Team': 'Brentford', 'Player': 'Keane Lewis-Potter', 'TransferType': 'In', 'OtherClub': 'Hull City', 'Fee_M_Euros': 20.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Mikkel Damsgaard', 'TransferType': 'In', 'OtherClub': 'Sampdoria', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Vitaly Janelt', 'TransferType': 'In', 'OtherClub': 'VfL Bochum', 'Fee_M_Euros': 0.6, 'Position': 'Midfielder', 'Importance': 0.13},

        # Forwards
        {'Team': 'Brentford', 'Player': 'Kevin Schade', 'TransferType': 'In', 'OtherClub': 'Freiburg', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Igor Thiago', 'TransferType': 'In', 'OtherClub': 'Club Brugge', 'Fee_M_Euros': 33.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Brentford', 'Player': 'Dango Ouattara', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Brentford', 'Player': 'Callum Wilson', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 10.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Brentford', 'Player': 'Jaidon Anthony', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Brentford', 'Player': 'Gustavo Nunes', 'TransferType': 'In', 'OtherClub': 'Grêmio', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Brentford', 'Player': 'Kaye Furo', 'TransferType': 'In', 'OtherClub': 'Club Brugge', 'Fee_M_Euros': 2.5, 'Position': 'Forward', 'Importance': 0.08},

        # Departures
        {'Team': 'Brentford', 'Player': 'Ivan Toney', 'TransferType': 'Out', 'OtherClub': 'Al-Ahli', 'Fee_M_Euros': 42.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Brentford', 'Player': 'David Raya', 'TransferType': 'Out', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 32.0, 'Position': 'Goalkeeper', 'Importance': 0.15},
        {'Team': 'Brentford', 'Player': 'Yoane Wissa', 'TransferType': 'Out', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 35.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Brentford', 'Player': 'Bryan Mbeumo', 'TransferType': 'Out', 'OtherClub': 'Man United', 'Fee_M_Euros': 65.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Brentford', 'Player': 'Christian Nørgaard', 'TransferType': 'Out', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.13},


        # Crystal Palace
        {'Team': 'Crystal Palace', 'Player': 'Walter Benítez', 'TransferType': 'In', 'OtherClub': 'PSV', 'Fee_M_Euros': 6.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Crystal Palace', 'Player': 'Axel Disasi', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 25.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Crystal Palace', 'Player': 'Benjamin Chilwell', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 20.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Crystal Palace', 'Player': 'Oscar Mingueza', 'TransferType': 'In', 'OtherClub': 'Celta Vigo', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Crystal Palace', 'Player': 'Takehiro Tomiyasu', 'TransferType': 'In', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Crystal Palace', 'Player': 'Quinten Timber', 'TransferType': 'In', 'OtherClub': 'Feyenoord', 'Fee_M_Euros': 28.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Crystal Palace', 'Player': 'Jørgen Strand Larsen', 'TransferType': 'In', 'OtherClub': 'Celta Vigo', 'Fee_M_Euros': 27.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Crystal Palace', 'Player': 'Ismaila Sarr', 'TransferType': 'In', 'OtherClub': 'Marseille', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Crystal Palace', 'Player': 'Dwight McNeil', 'TransferType': 'In', 'OtherClub': 'Everton', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Crystal Palace', 'Player': 'Eddie Nketiah', 'TransferType': 'In', 'OtherClub': 'Arsenal', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Crystal Palace', 'Player': 'Evann Guessand', 'TransferType': 'In', 'OtherClub': 'Nice', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Crystal Palace', 'Player': 'Yeremy Pino', 'TransferType': 'In', 'OtherClub': 'Villarreal', 'Fee_M_Euros': 32.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Crystal Palace', 'Player': 'Dario Osorio', 'TransferType': 'In', 'OtherClub': 'Midtjylland', 'Fee_M_Euros': 10.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Crystal Palace', 'Player': 'Michael Olise', 'TransferType': 'Out', 'OtherClub': 'Bayern Munich', 'Fee_M_Euros': 53.0, 'Position': 'Forward', 'Importance': 0.18},
        {'Team': 'Crystal Palace', 'Player': 'Joachim Andersen', 'TransferType': 'Out', 'OtherClub': 'Fulham', 'Fee_M_Euros': 30.0, 'Position': 'Defender', 'Importance': 0.15},
        {'Team': 'Crystal Palace', 'Player': 'Marc Guéhi', 'TransferType': 'Out', 'OtherClub': 'Man City', 'Fee_M_Euros': 60.0, 'Position': 'Defender', 'Importance': 0.18},

        # Everton
        # Goalkeepers
        {'Team': 'Everton', 'Player': 'Jordan Pickford', 'TransferType': 'In', 'OtherClub': 'Sunderland', 'Fee_M_Euros': 28.5, 'Position': 'Goalkeeper', 'Importance': 0.16},
        {'Team': 'Everton', 'Player': 'Mark Travers', 'TransferType': 'In', 'OtherClub': 'Bournemouth', 'Fee_M_Euros': 8.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Everton', 'Player': 'João Virgínia', 'TransferType': 'In', 'OtherClub': 'Arsenal Academy', 'Fee_M_Euros': 0.0, 'Position': 'Goalkeeper', 'Importance': 0.08},

        # Defenders
        {'Team': 'Everton', 'Player': 'Jarrad Branthwaite', 'TransferType': 'In', 'OtherClub': 'Carlisle United', 'Fee_M_Euros': 1.1, 'Position': 'Defender', 'Importance': 0.16},
        {'Team': 'Everton', 'Player': 'James Tarkowski', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 0.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Everton', 'Player': 'Jake O\'Brien', 'TransferType': 'In', 'OtherClub': 'Lyon', 'Fee_M_Euros': 19.5, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Everton', 'Player': 'Vitalii Mykolenko', 'TransferType': 'In', 'OtherClub': 'Dynamo Kyiv', 'Fee_M_Euros': 23.5, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Nathan Patterson', 'TransferType': 'In', 'OtherClub': 'Rangers', 'Fee_M_Euros': 14.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Everton', 'Player': 'Ainsley Maitland-Niles', 'TransferType': 'In', 'OtherClub': 'Lyon', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Everton', 'Player': 'Seamus Coleman', 'TransferType': 'In', 'OtherClub': 'Sligo Rovers', 'Fee_M_Euros': 0.1, 'Position': 'Defender', 'Importance': 0.09},

        # Midfielders
        {'Team': 'Everton', 'Player': 'Kiernan Dewsbury-Hall', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 35.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Everton', 'Player': 'James Garner', 'TransferType': 'In', 'OtherClub': 'Man United', 'Fee_M_Euros': 10.4, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Idrissa Gueye', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 4.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Abdoulaye Doucouré', 'TransferType': 'In', 'OtherClub': 'Watford', 'Fee_M_Euros': 22.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Hayden Hackney', 'TransferType': 'In', 'OtherClub': 'Middlesbrough', 'Fee_M_Euros': 22.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Merlin Röhl', 'TransferType': 'In', 'OtherClub': 'Freiburg', 'Fee_M_Euros': 20.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Everton', 'Player': 'Carlos Alcaraz', 'TransferType': 'In', 'OtherClub': 'Southampton', 'Fee_M_Euros': 18.0, 'Position': 'Midfielder', 'Importance': 0.12},

        # Forwards
        {'Team': 'Everton', 'Player': 'Jack Grealish', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 50.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Everton', 'Player': 'Brennan Johnson', 'TransferType': 'In', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Everton', 'Player': 'Thierno Barry', 'TransferType': 'In', 'OtherClub': 'Villarreal', 'Fee_M_Euros': 27.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Everton', 'Player': 'Beto', 'TransferType': 'In', 'OtherClub': 'Udinese', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Armando Broja', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 0.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Everton', 'Player': 'Jesper Lindstrøm', 'TransferType': 'In', 'OtherClub': 'Napoli', 'Fee_M_Euros': 0.0, 'Position': 'Forward', 'Importance': 0.12},

        # Departures
        {'Team': 'Everton', 'Player': 'Amadou Onana', 'TransferType': 'Out', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 59.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Everton', 'Player': 'Dominic Calvert-Lewin', 'TransferType': 'Out', 'OtherClub': 'Leeds', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Everton', 'Player': 'Iliman Ndiaye', 'TransferType': 'Out', 'OtherClub': 'Man City', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Everton', 'Player': 'Dwight McNeil', 'TransferType': 'Out', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Tim Iroegbunam', 'TransferType': 'Out', 'OtherClub': 'Hull', 'Fee_M_Euros': 11.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Everton', 'Player': 'Ben Godfrey', 'TransferType': 'Out', 'OtherClub': 'Atalanta', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.10},

        # Nott'm Forest
        {'Team': 'Nott\'m Forest', 'Player': 'John Victor', 'TransferType': 'In', 'OtherClub': 'Botafogo', 'Fee_M_Euros': 8.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Nott\'m Forest', 'Player': 'Ousmane Diomande', 'TransferType': 'In', 'OtherClub': 'Sporting CP', 'Fee_M_Euros': 40.0, 'Position': 'Defender', 'Importance': 0.15},
        {'Team': 'Nott\'m Forest', 'Player': 'Nikola Milenkovic', 'TransferType': 'In', 'OtherClub': 'Fiorentina', 'Fee_M_Euros': 14.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'Daniel Muñoz', 'TransferType': 'In', 'OtherClub': 'Crystal Palace', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Nott\'m Forest', 'Player': 'Luca Netz', 'TransferType': 'In', 'OtherClub': 'Borussia Monchengladbach', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Nott\'m Forest', 'Player': 'Nicolò Savona', 'TransferType': 'In', 'OtherClub': 'Juventus', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Nott\'m Forest', 'Player': 'Xaver Schlager', 'TransferType': 'In', 'OtherClub': 'RB Leipzig', 'Fee_M_Euros': 20.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'James McAtee', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 25.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'Igor Jesus', 'TransferType': 'In', 'OtherClub': 'Botafogo', 'Fee_M_Euros': 22.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'Arnaud Kalimuendo', 'TransferType': 'In', 'OtherClub': 'Rennes', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'Dan Ndoye', 'TransferType': 'In', 'OtherClub': 'Bologna', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Nott\'m Forest', 'Player': 'Anthony Elanga', 'TransferType': 'Out', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 45.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Nott\'m Forest', 'Player': 'Taiwo Awoniyi', 'TransferType': 'Out', 'OtherClub': 'Coventry', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Nott\'m Forest', 'Player': 'Moussa Niakhaté', 'TransferType': 'Out', 'OtherClub': 'Lyon', 'Fee_M_Euros': 32.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Nott\'m Forest', 'Player': 'Orel Mangala', 'TransferType': 'Out', 'OtherClub': 'Lyon', 'Fee_M_Euros': 23.0, 'Position': 'Midfielder', 'Importance': 0.12},

        # Leeds (Promoted)
        {'Team': 'Leeds', 'Player': 'James Trafford', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 18.0, 'Position': 'Goalkeeper', 'Importance': 0.13},
        {'Team': 'Leeds', 'Player': 'Lucas Perri', 'TransferType': 'In', 'OtherClub': 'Lyon', 'Fee_M_Euros': 10.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Leeds', 'Player': 'Jayden Bogle', 'TransferType': 'In', 'OtherClub': 'Sheffield United', 'Fee_M_Euros': 6.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Leeds', 'Player': 'Gabriel Gudmundsson', 'TransferType': 'In', 'OtherClub': 'Lille', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Leeds', 'Player': 'Tarik Muharemović', 'TransferType': 'In', 'OtherClub': 'Juventus', 'Fee_M_Euros': 8.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Leeds', 'Player': 'Joe Rodon', 'TransferType': 'In', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Leeds', 'Player': 'Jaka Bijol', 'TransferType': 'In', 'OtherClub': 'Udinese', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Leeds', 'Player': 'James Justin', 'TransferType': 'In', 'OtherClub': 'Leicester', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Leeds', 'Player': 'Nico Elvedi', 'TransferType': 'In', 'OtherClub': 'Borussia Monchengladbach', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Leeds', 'Player': 'Sean Longstaff', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Leeds', 'Player': 'Anton Stach', 'TransferType': 'In', 'OtherClub': 'Hoffenheim', 'Fee_M_Euros': 16.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Leeds', 'Player': 'Ao Tanaka', 'TransferType': 'In', 'OtherClub': 'Fortuna Dusseldorf', 'Fee_M_Euros': 4.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Leeds', 'Player': 'Dominic Calvert-Lewin', 'TransferType': 'In', 'OtherClub': 'Everton', 'Fee_M_Euros': 25.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Leeds', 'Player': 'Harry Wilson', 'TransferType': 'In', 'OtherClub': 'Fulham', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Leeds', 'Player': 'Noah Okafor', 'TransferType': 'In', 'OtherClub': 'AC Milan', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Leeds', 'Player': 'Lukas Nmecha', 'TransferType': 'In', 'OtherClub': 'Wolfsburg', 'Fee_M_Euros': 10.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Leeds', 'Player': 'Jean-Mattéo Bahoya', 'TransferType': 'In', 'OtherClub': 'Eintracht Frankfurt', 'Fee_M_Euros': 8.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Leeds', 'Player': 'Archie Gray', 'TransferType': 'Out', 'OtherClub': 'Tottenham', 'Fee_M_Euros': 41.0, 'Position': 'Midfielder', 'Importance': 0.16},
        {'Team': 'Leeds', 'Player': 'Georginio Rutter', 'TransferType': 'Out', 'OtherClub': 'Brighton', 'Fee_M_Euros': 47.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Leeds', 'Player': 'Crysencio Summerville', 'TransferType': 'Out', 'OtherClub': 'West Ham', 'Fee_M_Euros': 29.0, 'Position': 'Forward', 'Importance': 0.18},

        # Sunderland
        {'Team': 'Sunderland', 'Player': 'Robin Roefs', 'TransferType': 'In', 'OtherClub': 'NEC Nijmegen', 'Fee_M_Euros': 6.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Sunderland', 'Player': 'Omar Alderete', 'TransferType': 'In', 'OtherClub': 'Getafe', 'Fee_M_Euros': 10.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Sunderland', 'Player': 'Kevin Danso', 'TransferType': 'In', 'OtherClub': 'Lens', 'Fee_M_Euros': 22.0, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Sunderland', 'Player': 'Reinildo Mandava', 'TransferType': 'In', 'OtherClub': 'Atletico Madrid', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Sunderland', 'Player': 'Thomas Meunier', 'TransferType': 'In', 'OtherClub': 'Lille', 'Fee_M_Euros': 5.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Sunderland', 'Player': 'Nordi Mukiele', 'TransferType': 'In', 'OtherClub': 'PSG', 'Fee_M_Euros': 15.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Sunderland', 'Player': 'Enzo Le Fée', 'TransferType': 'In', 'OtherClub': 'Roma', 'Fee_M_Euros': 20.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Sunderland', 'Player': 'Noah Sadiki', 'TransferType': 'In', 'OtherClub': 'Union SG', 'Fee_M_Euros': 12.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Sunderland', 'Player': 'Granit Xhaka', 'TransferType': 'In', 'OtherClub': 'Bayer Leverkusen', 'Fee_M_Euros': 25.0, 'Position': 'Midfielder', 'Importance': 0.17},
        {'Team': 'Sunderland', 'Player': 'Brian Brobbey', 'TransferType': 'In', 'OtherClub': 'Ajax', 'Fee_M_Euros': 30.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Sunderland', 'Player': 'Wilson Isidor', 'TransferType': 'In', 'OtherClub': 'Zenit', 'Fee_M_Euros': 6.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Sunderland', 'Player': 'Nilson Angulo', 'TransferType': 'In', 'OtherClub': 'Anderlecht', 'Fee_M_Euros': 8.0, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Sunderland', 'Player': 'Jack Clarke', 'TransferType': 'Out', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.18},

        # Ipswich
        {'Team': 'Ipswich', 'Player': 'Arijanet Muric', 'TransferType': 'In', 'OtherClub': 'Burnley', 'Fee_M_Euros': 9.5, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Ipswich', 'Player': 'Kjell Scherpen', 'TransferType': 'In', 'OtherClub': 'Brighton', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Ipswich', 'Player': 'Jacob Greaves', 'TransferType': 'In', 'OtherClub': 'Hull', 'Fee_M_Euros': 21.5, 'Position': 'Defender', 'Importance': 0.14},
        {'Team': 'Ipswich', 'Player': 'Ben Johnson', 'TransferType': 'In', 'OtherClub': 'West Ham', 'Fee_M_Euros': 0.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Ipswich', 'Player': 'Issa Diop', 'TransferType': 'In', 'OtherClub': 'Fulham', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Ipswich', 'Player': 'Kalvin Phillips', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Ipswich', 'Player': 'Jens-Lys Cajuste', 'TransferType': 'In', 'OtherClub': 'Napoli', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Ipswich', 'Player': 'Omari Hutchinson', 'TransferType': 'In', 'OtherClub': 'Chelsea', 'Fee_M_Euros': 23.5, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Ipswich', 'Player': 'Jack Clarke', 'TransferType': 'In', 'OtherClub': 'Sunderland', 'Fee_M_Euros': 18.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Ipswich', 'Player': 'Julio Enciso', 'TransferType': 'In', 'OtherClub': 'Brighton', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Ipswich', 'Player': 'Abdul Fatawu', 'TransferType': 'In', 'OtherClub': 'Leicester', 'Fee_M_Euros': 17.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Ipswich', 'Player': 'Liam Delap', 'TransferType': 'In', 'OtherClub': 'Man City', 'Fee_M_Euros': 17.8, 'Position': 'Forward', 'Importance': 0.15},
        {'Team': 'Ipswich', 'Player': 'Daizen Maeda', 'TransferType': 'In', 'OtherClub': 'Celtic', 'Fee_M_Euros': 14.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Ipswich', 'Player': 'Vaclav Hladky', 'TransferType': 'Out', 'OtherClub': 'Burnley', 'Fee_M_Euros': 0.0, 'Position': 'Goalkeeper', 'Importance': 0.10},
        {'Team': 'Ipswich', 'Player': 'Luke Woolfenden', 'TransferType': 'Out', 'OtherClub': 'Coventry', 'Fee_M_Euros': 4.0, 'Position': 'Defender', 'Importance': 0.11},

        # Coventry (Promoted)
        {'Team': 'Coventry', 'Player': 'Daniel Bentley', 'TransferType': 'In', 'OtherClub': 'Wolves', 'Fee_M_Euros': 3.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Coventry', 'Player': 'Aurèle Amenda', 'TransferType': 'In', 'OtherClub': 'Eintracht Frankfurt', 'Fee_M_Euros': 12.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Coventry', 'Player': 'Kaine Kesler-Hayden', 'TransferType': 'In', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 5.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Coventry', 'Player': 'Ethan Pinnock', 'TransferType': 'In', 'OtherClub': 'Brentford', 'Fee_M_Euros': 8.0, 'Position': 'Defender', 'Importance': 0.13},
        {'Team': 'Coventry', 'Player': 'Luke Woolfenden', 'TransferType': 'In', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 4.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Coventry', 'Player': 'Matt Grimes', 'TransferType': 'In', 'OtherClub': 'Swansea', 'Fee_M_Euros': 6.0, 'Position': 'Midfielder', 'Importance': 0.12},
        {'Team': 'Coventry', 'Player': 'Gustavo Hamer', 'TransferType': 'In', 'OtherClub': 'Sheffield United', 'Fee_M_Euros': 15.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Coventry', 'Player': 'Frank Onyeka', 'TransferType': 'In', 'OtherClub': 'Brentford', 'Fee_M_Euros': 10.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Coventry', 'Player': 'Jack Rudoni', 'TransferType': 'In', 'OtherClub': 'Huddersfield', 'Fee_M_Euros': 6.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Coventry', 'Player': 'Taiwo Awoniyi', 'TransferType': 'In', 'OtherClub': 'Nott\'m Forest', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.16},
        {'Team': 'Coventry', 'Player': 'Loum Tchaouna', 'TransferType': 'In', 'OtherClub': 'Lazio', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Coventry', 'Player': 'Brandon Thomas-Asante', 'TransferType': 'In', 'OtherClub': 'West Brom', 'Fee_M_Euros': 2.5, 'Position': 'Forward', 'Importance': 0.11},
        {'Team': 'Coventry', 'Player': 'Callum O\'Hare', 'TransferType': 'Out', 'OtherClub': 'Sheffield United', 'Fee_M_Euros': 0.0, 'Position': 'Midfielder', 'Importance': 0.14},

        # Hull (Promoted)
        {'Team': 'Hull', 'Player': 'Jack Butland', 'TransferType': 'In', 'OtherClub': 'Rangers', 'Fee_M_Euros': 5.0, 'Position': 'Goalkeeper', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Konstantinos Tzolakis', 'TransferType': 'In', 'OtherClub': 'Olympiacos', 'Fee_M_Euros': 6.0, 'Position': 'Goalkeeper', 'Importance': 0.11},
        {'Team': 'Hull', 'Player': 'Charlie Hughes', 'TransferType': 'In', 'OtherClub': 'Wigan', 'Fee_M_Euros': 4.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Ryan Giles', 'TransferType': 'In', 'OtherClub': 'Luton', 'Fee_M_Euros': 5.0, 'Position': 'Defender', 'Importance': 0.11},
        {'Team': 'Hull', 'Player': 'Brooke Norton-Cuffy', 'TransferType': 'In', 'OtherClub': 'Genoa', 'Fee_M_Euros': 2.0, 'Position': 'Defender', 'Importance': 0.10},
        {'Team': 'Hull', 'Player': 'Matthew Targett', 'TransferType': 'In', 'OtherClub': 'Newcastle', 'Fee_M_Euros': 6.0, 'Position': 'Defender', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Lucas Gourna-Douath', 'TransferType': 'In', 'OtherClub': 'Salzburg', 'Fee_M_Euros': 12.0, 'Position': 'Midfielder', 'Importance': 0.14},
        {'Team': 'Hull', 'Player': 'Tim Iroegbunam', 'TransferType': 'In', 'OtherClub': 'Everton', 'Fee_M_Euros': 11.0, 'Position': 'Midfielder', 'Importance': 0.13},
        {'Team': 'Hull', 'Player': 'Hidemasa Morita', 'TransferType': 'In', 'OtherClub': 'Sporting CP', 'Fee_M_Euros': 14.0, 'Position': 'Midfielder', 'Importance': 0.15},
        {'Team': 'Hull', 'Player': 'Mohamed Belloumi', 'TransferType': 'In', 'OtherClub': 'Farense', 'Fee_M_Euros': 5.5, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Joe Gelhardt', 'TransferType': 'In', 'OtherClub': 'Leeds', 'Fee_M_Euros': 6.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Oliver McBurnie', 'TransferType': 'In', 'OtherClub': 'Las Palmas', 'Fee_M_Euros': 0.0, 'Position': 'Forward', 'Importance': 0.12},
        {'Team': 'Hull', 'Player': 'Benjamin Tzolis', 'TransferType': 'In', 'OtherClub': 'Club Brugge', 'Fee_M_Euros': 15.0, 'Position': 'Forward', 'Importance': 0.14},
        {'Team': 'Hull', 'Player': 'Mohamed-Ali Cho', 'TransferType': 'In', 'OtherClub': 'Nice', 'Fee_M_Euros': 12.0, 'Position': 'Forward', 'Importance': 0.13},
        {'Team': 'Hull', 'Player': 'Jacob Greaves', 'TransferType': 'Out', 'OtherClub': 'Ipswich', 'Fee_M_Euros': 21.5, 'Position': 'Defender', 'Importance': 0.16},
        {'Team': 'Hull', 'Player': 'Jaden Philogene', 'TransferType': 'Out', 'OtherClub': 'Aston Villa', 'Fee_M_Euros': 18.0, 'Position': 'Forward', 'Importance': 0.16}
    ]
    df = pd.DataFrame(transfers)
    path = os.path.join(raw_dir, "transfers.csv")
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} player transfer records to {path}")

def save_squad_values(raw_dir='data/raw'):
    """Save squad market values from Transfermarkt for the 2026/27 season (updated with net transfers)."""
    os.makedirs(raw_dir, exist_ok=True)
    squad_values = {
        'Arsenal': 1170.0, # in Millions of Euros (Transfermarkt official 2024/25)
        'Man City': 1340.0,
        'Chelsea': 1485.0,
        'Liverpool': 1250.0,
        'Tottenham': 1180.0,
        'Man United': 1150.0,
        'Brighton': 720.0,
        'Bournemouth': 620.0,
        'Newcastle': 640.0,
        'Brentford': 600.0,
        'Aston Villa': 685.0,
        'Nott\'m Forest': 610.0,
        'Crystal Palace': 560.0,
        'Everton': 530.0,
        'Leeds': 480.0,
        'Sunderland': 450.0,
        'Fulham': 440.0,
        'Ipswich': 360.0,
        'Coventry': 320.0,
        'Hull': 280.0
    }
    df = pd.DataFrame(list(squad_values.items()), columns=['Team', 'MarketValue_M_Euros'])
    path = os.path.join(raw_dir, "squad_values.csv")
    df.to_csv(path, index=False)
    print(f"Saved squad market values to {path}")

def save_managers(raw_dir='data/raw'):
    """Save manager metadata lookup for the 2026/27 season."""
    os.makedirs(raw_dir, exist_ok=True)
    managers = [
        {'Team': 'Arsenal', 'Manager': 'Mikel Arteta', 'AppointedDate': '2019-12-20'},
        {'Team': 'Aston Villa', 'Manager': 'Unai Emery', 'AppointedDate': '2022-11-01'},
        {'Team': 'Bournemouth', 'Manager': 'Marco Rose', 'AppointedDate': '2026-06-01'},
        {'Team': 'Brentford', 'Manager': 'Keith Andrews', 'AppointedDate': '2026-06-15'},
        {'Team': 'Brighton', 'Manager': 'Fabian Hürzeler', 'AppointedDate': '2024-06-15'},
        {'Team': 'Chelsea', 'Manager': 'Xabi Alonso', 'AppointedDate': '2026-06-01'},
        {'Team': 'Coventry', 'Manager': 'Frank Lampard', 'AppointedDate': '2026-07-01'},
        {'Team': 'Crystal Palace', 'Manager': 'Pierre Sage', 'AppointedDate': '2026-06-10'},
        {'Team': 'Everton', 'Manager': 'David Moyes', 'AppointedDate': '2026-05-15'},
        {'Team': 'Fulham', 'Manager': 'Álvaro Arbeloa', 'AppointedDate': '2026-06-05'},
        {'Team': 'Hull', 'Manager': 'Sergej Jakirović', 'AppointedDate': '2026-06-20'},
        {'Team': 'Ipswich', 'Manager': 'Gary O\'Neil', 'AppointedDate': '2026-06-01'},
        {'Team': 'Leeds', 'Manager': 'Daniel Farke', 'AppointedDate': '2023-07-04'},
        {'Team': 'Liverpool', 'Manager': 'Andoni Iraola', 'AppointedDate': '2026-06-01'},
        {'Team': 'Man City', 'Manager': 'Enzo Maresca', 'AppointedDate': '2026-06-01'},
        {'Team': 'Man United', 'Manager': 'Michael Carrick', 'AppointedDate': '2026-05-22'},
        {'Team': 'Newcastle', 'Manager': 'Eddie Howe', 'AppointedDate': '2021-11-08'},
        {'Team': 'Nott\'m Forest', 'Manager': 'Oliver Glasner', 'AppointedDate': '2024-02-19'},
        {'Team': 'Sunderland', 'Manager': 'Régis Le Bris', 'AppointedDate': '2024-06-22'},
        {'Team': 'Tottenham', 'Manager': 'Roberto De Zerbi', 'AppointedDate': '2026-06-01'}
    ]
    df = pd.DataFrame(managers)
    path = os.path.join(raw_dir, "managers.csv")
    df.to_csv(path, index=False)
    print(f"Saved manager metadata to {path}")

def download_current_season_results(raw_dir='data/raw/historical'):
    """
    Download 2026/27 match results and stats (shots, shots on target, red cards, HxG/AxG)
    from football-data.co.uk. Falls back cleanly to cached E0_2627.csv if offline.
    """
    os.makedirs(raw_dir, exist_ok=True)
    url = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
    dest_path = os.path.join(raw_dir, "E0_2627.csv")

    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 100:
            with open(dest_path, 'wb') as f:
                f.write(resp.content)
            print(f"Downloaded live 2026/27 stats feed to {dest_path}")
    except Exception as e:
        print(f"Warning: could not reach football-data.co.uk ({e}); using local cache if present.")

    if not os.path.exists(dest_path):
        return pd.DataFrame()

    df = pd.read_csv(dest_path, on_bad_lines='skip').dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']).copy()
    df['HomeTeam'] = df['HomeTeam'].apply(clean_team_name)
    df['AwayTeam'] = df['AwayTeam'].apply(clean_team_name)
    return df


def _fetch_the_odds_api_rows():
    """Optional supplemental live odds feed via The Odds API when THE_ODDS_API_KEY env var is set."""
    api_key = os.environ.get('THE_ODDS_API_KEY', '').strip()
    if not api_key:
        return pd.DataFrame()
    url = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds/"
    try:
        resp = requests.get(
            url,
            params={'apiKey': api_key, 'regions': 'uk,eu', 'markets': 'h2h,totals,spreads', 'oddsFormat': 'decimal'},
            timeout=15,
        )
        if resp.status_code != 200:
            resp = requests.get(
                url,
                params={'apiKey': api_key, 'regions': 'uk,eu', 'markets': 'h2h,totals', 'oddsFormat': 'decimal'},
                timeout=15,
            )
        if resp.status_code != 200:
            return pd.DataFrame()
        rows = []
        for ev in resp.json():
            home = clean_team_name(ev.get('home_team', ''))
            away = clean_team_name(ev.get('away_team', ''))
            date_str = str(ev.get('commence_time', ''))[:10]
            h_prices, d_prices, a_prices, o25_prices, u25_prices = [], [], [], [], []
            ah_lines, ahh_prices, aha_prices = [], [], []
            for bm in ev.get('bookmakers', []):
                for mkt in bm.get('markets', []):
                    mkey = mkt.get('key')
                    if mkey == 'h2h':
                        for oc in mkt.get('outcomes', []):
                            nm = clean_team_name(oc.get('name', ''))
                            pr = float(oc.get('price', 0))
                            if pr > 1.0:
                                if nm == home:
                                    h_prices.append(pr)
                                elif nm == away:
                                    a_prices.append(pr)
                                elif oc.get('name', '').lower() == 'draw':
                                    d_prices.append(pr)
                    elif mkey == 'totals':
                        for oc in mkt.get('outcomes', []):
                            if oc.get('point') == 2.5 and float(oc.get('price', 0)) > 1.0:
                                if oc.get('name') == 'Over':
                                    o25_prices.append(float(oc['price']))
                                elif oc.get('name') == 'Under':
                                    u25_prices.append(float(oc['price']))
                    elif mkey == 'spreads':
                        outcomes = mkt.get('outcomes', [])
                        h_oc = next((o for o in outcomes if clean_team_name(o.get('name', '')) == home and o.get('point') is not None), None)
                        a_oc = next((o for o in outcomes if clean_team_name(o.get('name', '')) == away and o.get('point') is not None), None)
                        if h_oc and a_oc and float(h_oc.get('price', 0)) > 1.0 and float(a_oc.get('price', 0)) > 1.0:
                            ah_lines.append(float(h_oc['point']))
                            ahh_prices.append(float(h_oc['price']))
                            aha_prices.append(float(a_oc['price']))
            if h_prices and d_prices and a_prices:
                ah_med = round(float(np.median(ah_lines)), 2) if ah_lines else np.nan
                rows.append({
                    'Div': 'E0',
                    'Date': date_str,
                    'HomeTeam': home,
                    'AwayTeam': away,
                    'AvgH': round(sum(h_prices) / len(h_prices), 3),
                    'AvgD': round(sum(d_prices) / len(d_prices), 3),
                    'AvgA': round(sum(a_prices) / len(a_prices), 3),
                    'MaxH': round(max(h_prices), 3),
                    'MaxD': round(max(d_prices), 3),
                    'MaxA': round(max(a_prices), 3),
                    'Avg>2.5': round(sum(o25_prices) / len(o25_prices), 3) if o25_prices else np.nan,
                    'Avg<2.5': round(sum(u25_prices) / len(u25_prices), 3) if u25_prices else np.nan,
                    'Max>2.5': round(max(o25_prices), 3) if o25_prices else np.nan,
                    'AHh': ah_med,
                    'AvgAHH': round(sum(ahh_prices) / len(ahh_prices), 3) if ahh_prices else np.nan,
                    'AvgAHA': round(sum(aha_prices) / len(aha_prices), 3) if aha_prices else np.nan,
                    'MaxAHH': round(max(ahh_prices), 3) if ahh_prices else np.nan,
                    'MaxAHA': round(max(aha_prices), 3) if aha_prices else np.nan,
                })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Warning: The Odds API fetch skipped ({e}).")
        return pd.DataFrame()


def download_upcoming_odds(raw_dir='data/raw'):
    """
    Download upcoming EPL fixture bookmaker odds (1X2, Over/Under 2.5, Asian Handicap)
    from football-data.co.uk/fixtures.csv and optionally supplement from The Odds API
    when THE_ODDS_API_KEY is set. Falls back cleanly to cached CSV if offline.
    """
    os.makedirs(raw_dir, exist_ok=True)
    dest_path = os.path.join(raw_dir, "upcoming_odds.csv")
    url = "https://www.football-data.co.uk/fixtures.csv"

    frames = []
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(url, timeout=15, headers=headers)
        if resp.status_code == 200 and len(resp.content) > 100:
            import io
            text = resp.content.decode('utf-8-sig', errors='replace')
            raw_df = pd.read_csv(io.StringIO(text), on_bad_lines='skip')
            div_col = 'Div' if 'Div' in raw_df.columns else raw_df.columns[0]
            e0 = raw_df[raw_df[div_col] == 'E0'].dropna(subset=['HomeTeam', 'AwayTeam']).copy()
            if not e0.empty:
                e0['HomeTeam'] = e0['HomeTeam'].apply(clean_team_name)
                e0['AwayTeam'] = e0['AwayTeam'].apply(clean_team_name)
                frames.append(e0)
    except Exception as e:
        print(f"Warning: could not fetch live upcoming odds ({e}); keeping cached CSV if present.")

    odds_api_df = _fetch_the_odds_api_rows()
    if not odds_api_df.empty:
        frames.append(odds_api_df)

    if frames:
        merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['HomeTeam', 'AwayTeam'], keep='first')
        merged.to_csv(dest_path, index=False)
        print(f"Synced {len(merged)} upcoming EPL odds rows to {dest_path}")
        return merged

    if os.path.exists(dest_path):
        df = pd.read_csv(dest_path, on_bad_lines='skip').dropna(subset=['HomeTeam', 'AwayTeam']).copy()
        df['HomeTeam'] = df['HomeTeam'].apply(clean_team_name)
        df['AwayTeam'] = df['AwayTeam'].apply(clean_team_name)
        return df
    return pd.DataFrame()


def _parse_fpl_return_date(news, start_dt, status):
    """Estimate injury end date from FPL player news string, anchored to season calendar."""
    season_end_year = start_dt.year + 1 if start_dt.month >= 7 else start_dt.year
    season_end = pd.Timestamp(year=season_end_year, month=5, day=30)
    news_str = str(news or '')
    m = re.search(r'(\d{1,2}\s+[A-Za-z]{3})', news_str)
    if m:
        for year in (start_dt.year, start_dt.year + 1):
            parsed = pd.to_datetime(f"{m.group(1)} {year}", format="%d %b %Y", errors="coerce")
            if pd.notna(parsed) and parsed >= start_dt - pd.Timedelta(days=14):
                return max(start_dt, min(parsed, season_end))

    news_low = news_str.lower()
    if 'end of season' in news_low or 'rest of the season' in news_low:
        return max(start_dt, season_end)
    if 'unknown return' in news_low:
        return min(season_end, start_dt + pd.Timedelta(days=45))
    if status == 'd' or status == 'n':
        return min(season_end, start_dt + pd.Timedelta(days=10))
    if status == 's':
        return min(season_end, start_dt + pd.Timedelta(days=14))
    return min(season_end, start_dt + pd.Timedelta(days=28))


_FPL_STATUS_LABELS = {
    'i': 'Injured',
    'd': 'Doubtful',
    's': 'Suspended',
    'n': 'Unavailable',
}


def sync_live_injuries(raw_dir='data/raw', bootstrap_json=None, ref_date=None):
    """
    Sync live Premier League injuries, suspensions, and next-game unavailability
    from the FPL bootstrap-static API into data/raw/injuries_mock.csv.
    Falls back cleanly to keeping existing CSV when offline.
    """
    os.makedirs(raw_dir, exist_ok=True)
    injuries_path = os.path.join(raw_dir, "injuries_mock.csv")

    if bootstrap_json is None:
        try:
            resp = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15, headers=_FPL_HEADERS)
            if resp.status_code != 200:
                print(f"Warning: FPL injury sync received HTTP {resp.status_code}; keeping existing {injuries_path}.")
                return pd.read_csv(injuries_path) if os.path.exists(injuries_path) else pd.DataFrame()
            bootstrap_json = resp.json()
        except Exception as e:
            print(f"Warning: FPL injury sync skipped ({e}); keeping existing {injuries_path}.")
            return pd.read_csv(injuries_path) if os.path.exists(injuries_path) else pd.DataFrame()

    teams_raw = bootstrap_json.get('teams', [])
    elements = bootstrap_json.get('elements', [])
    if not teams_raw or not elements:
        print(f"Warning: FPL bootstrap payload empty; keeping existing {injuries_path}.")
        return pd.read_csv(injuries_path) if os.path.exists(injuries_path) else pd.DataFrame()

    id_to_team = {t['id']: clean_team_name(t['name']) for t in teams_raw}
    pos_map = {1: 'Goalkeeper', 2: 'Defender', 3: 'Midfielder', 4: 'Forward'}
    ref_dt = pd.Timestamp(ref_date).normalize() if ref_date is not None else pd.Timestamp.today().normalize()

    # Compute per-team max minutes so player Importance reflects actual squad role
    team_max_mins = {}
    for el in elements:
        tid = el.get('team')
        mins = float(el.get('minutes') or 0)
        if mins > team_max_mins.get(tid, 0.0):
            team_max_mins[tid] = mins

    rows = []
    for el in elements:
        status = el.get('status', 'a')
        chance = el.get('chance_of_playing_next_round')
        news = str(el.get('news') or '').strip()
        is_flagged = status in {'i', 'd', 's', 'n'} or (
            status != 'u' and chance in (0, 25, 50, 75) and bool(news)
        )
        if not is_flagged:
            continue

        minutes = float(el.get('minutes') or 0)
        total_pts = float(el.get('total_points') or 0)
        selected = float(el.get('selected_by_percent') or 0)
        now_cost = float(el.get('now_cost') or 0)
        # Filter out non-playing academy fringe players with zero first-team minutes
        if minutes <= 0 and selected < 0.5 and now_cost < 50:
            continue

        tid = el.get('team')
        team_name = id_to_team.get(tid)
        if not team_name:
            continue

        max_m = max(team_max_mins.get(tid, 900.0), 180.0)
        base_imp = 0.05 + 0.08 * min(1.0, minutes / max_m) + 0.03 * min(1.0, total_pts / 50.0)
        if chance in (25, 50, 75):
            base_imp *= (1.0 - float(chance) / 100.0)
        importance = round(max(0.04, min(0.18, base_imp)), 2)

        news_added = el.get('news_added')
        parsed_start = pd.to_datetime(str(news_added)[:10], errors='coerce') if news_added else pd.NaT
        start_dt = parsed_start.normalize() if pd.notna(parsed_start) else ref_dt
        if start_dt > ref_dt:
            start_dt = ref_dt
        end_dt = _parse_fpl_return_date(news, ref_dt, status)
        if end_dt < start_dt:
            end_dt = start_dt

        chance_pct = int(chance) if chance is not None else (50 if status == 'd' else 0)
        status_label = _FPL_STATUS_LABELS.get(status, 'Doubtful' if chance_pct > 0 else 'Unavailable')
        full_name = f"{el.get('first_name', '')} {el.get('second_name', '')}".strip() or str(el.get('web_name', 'Unknown'))
        rows.append({
            'Team': team_name,
            'Player': full_name,
            'Position': pos_map.get(el.get('element_type'), 'Midfielder'),
            'Status': status_label,
            'Chance%': chance_pct,
            'Importance': importance,
            'StartDate': start_dt.strftime('%Y-%m-%d'),
            'EndDate': end_dt.strftime('%Y-%m-%d'),
            'News': news,
        })

    if not rows:
        print(f"Warning: No active first-team injuries parsed from FPL feed; keeping existing {injuries_path}.")
        return pd.read_csv(injuries_path) if os.path.exists(injuries_path) else pd.DataFrame()

    inj_df = pd.DataFrame(rows).sort_values(['Team', 'Importance', 'Player'], ascending=[True, False, True]).reset_index(drop=True)
    inj_df.to_csv(injuries_path, index=False)
    print(f"Synced {len(inj_df)} live EPL injury/suspension records from FPL API to {injuries_path}")
    return inj_df


def sync_fpl_players(raw_dir='data/raw', bootstrap_json=None):
    """
    Extract active EPL player stats (xG, xA, xGI, minutes, price, ownership, availability)
    from FPL bootstrap-static JSON into data/raw/fpl_players.csv.
    Falls back cleanly to keeping existing CSV when offline.
    """
    os.makedirs(raw_dir, exist_ok=True)
    players_path = os.path.join(raw_dir, "fpl_players.csv")

    if bootstrap_json is None:
        try:
            resp = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15, headers=_FPL_HEADERS)
            if resp.status_code == 200:
                bootstrap_json = resp.json()
        except Exception as e:
            print(f"Warning: could not fetch FPL player feed ({e}); keeping existing {players_path}.")
            return pd.read_csv(players_path) if os.path.exists(players_path) else pd.DataFrame()

    if not bootstrap_json or 'elements' not in bootstrap_json:
        return pd.read_csv(players_path) if os.path.exists(players_path) else pd.DataFrame()

    teams_raw = bootstrap_json.get('teams', [])
    id_to_team = {t['id']: clean_team_name(t['name']) for t in teams_raw}
    pos_map = {1: 'Goalkeeper', 2: 'Defender', 3: 'Midfielder', 4: 'Forward'}

    rows = []
    for el in bootstrap_json.get('elements', []):
        status = str(el.get('status', 'a'))
        if status == 'u':
            continue
        minutes = int(el.get('minutes') or 0)
        tsb = float(el.get('selected_by_percent') or 0.0)
        if minutes < 90 and tsb < 1.0:
            continue

        team = id_to_team.get(el.get('team'))
        if not team:
            continue

        chance = el.get('chance_of_playing_next_round')
        if chance is None:
            chance = 100.0 if status == 'a' else (50.0 if status == 'd' else 0.0)

        rows.append({
            'PlayerID': int(el.get('id', 0)),
            'Player': str(el.get('web_name') or el.get('second_name') or '').strip(),
            'FullName': f"{el.get('first_name', '')} {el.get('second_name', '')}".strip(),
            'Team': team,
            'Position': pos_map.get(el.get('element_type'), 'Midfielder'),
            'Price': round(float(el.get('now_cost') or 50) / 10.0, 1),
            'TSB%': round(tsb, 1),
            'Minutes': minutes,
            'TotalPoints': int(el.get('total_points') or 0),
            'Form': round(float(el.get('form') or 0.0), 2),
            'xG': round(float(el.get('expected_goals') or 0.0), 2),
            'xA': round(float(el.get('expected_assists') or 0.0), 2),
            'xGI': round(float(el.get('expected_goal_involvements') or 0.0), 2),
            'xGC': round(float(el.get('expected_goals_conceded') or 0.0), 2),
            'xG_per_90': round(float(el.get('expected_goals_per_90') or 0.0), 3),
            'xA_per_90': round(float(el.get('expected_assists_per_90') or 0.0), 3),
            'xGI_per_90': round(float(el.get('expected_goal_involvements_per_90') or 0.0), 3),
            'ICT': round(float(el.get('ict_index') or 0.0), 1),
            'Status': status,
            'ChanceOfPlaying': float(chance),
        })

    if not rows:
        return pd.read_csv(players_path) if os.path.exists(players_path) else pd.DataFrame()

    p_df = pd.DataFrame(rows).sort_values(['xGI', 'TotalPoints'], ascending=[False, False]).reset_index(drop=True)
    p_df.to_csv(players_path, index=False)
    print(f"Synced {len(p_df)} active EPL players from FPL API to {players_path}")
    return p_df


def sync_live_fixtures_and_results(raw_dir='data/raw', hist_dir='data/raw/historical', sync_injuries=True):
    """
    Synchronize 2026/27 fixtures, explicit official MatchDay numbers, live scorelines,
    and optionally live injury/suspension availability from the FPL API + football-data.co.uk E0_2627.csv.
    Falls back cleanly to existing fixtures_raw.csv (ensuring MatchDay exists) if offline.
    """
    os.makedirs(raw_dir, exist_ok=True)
    fixtures_csv_path = os.path.join(raw_dir, "fixtures_raw.csv")

    e0_df = download_current_season_results(raw_dir=hist_dir)
    download_upcoming_odds(raw_dir=raw_dir)
    e0_scores = {}
    if not e0_df.empty:
        for _, r in e0_df.iterrows():
            e0_scores[(r['HomeTeam'], r['AwayTeam'])] = (int(r['FTHG']), int(r['FTAG']))

    try:
        boot = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15, headers=_FPL_HEADERS)
        boot_data = boot.json() if boot.status_code == 200 else None
        if sync_injuries and boot_data is not None:
            sync_live_injuries(raw_dir=raw_dir, bootstrap_json=boot_data)
        if boot_data is not None:
            sync_fpl_players(raw_dir=raw_dir, bootstrap_json=boot_data)

        fixt = requests.get("https://fantasy.premierleague.com/api/fixtures/", timeout=15, headers=_FPL_HEADERS)
        if boot_data is not None and fixt.status_code == 200:
            teams_raw = boot_data.get('teams', [])
            id_to_canonical = {t['id']: clean_team_name(t['name']) for t in teams_raw}
            id_to_full = {t['id']: t['name'] for t in teams_raw}

            # Preserve existing full display names if already present in fixtures_raw.csv
            existing_summaries = {}
            if os.path.exists(fixtures_csv_path):
                old_df = pd.read_csv(fixtures_csv_path)
                for _, orow in old_df.iterrows():
                    base_sum = re.sub(r'\s*\(\d+-\d+\)', '', str(orow.get('Summary', ''))).strip()
                    existing_summaries[(orow['HomeTeam'], orow['AwayTeam'])] = base_sum

            rows = []
            fpl_fixtures = fixt.json()
            for idx, item in enumerate(fpl_fixtures):
                h_id, a_id = item.get('team_h'), item.get('team_a')
                home = id_to_canonical.get(h_id, str(h_id))
                away = id_to_canonical.get(a_id, str(a_id))

                kickoff = item.get('kickoff_time')
                date_str = str(kickoff)[:10] if kickoff else '2027-05-30'
                event_num = item.get('event')
                matchday = int(event_num) if event_num is not None else (idx // 10 + 1)

                base_sum = existing_summaries.get(
                    (home, away),
                    f"{id_to_full.get(h_id, home)} - {id_to_full.get(a_id, away)}"
                )

                if (item.get('finished') or item.get('finished_provisional')) and item.get('team_h_score') is not None and item.get('team_a_score') is not None:
                    hg, ag = int(item['team_h_score']), int(item['team_a_score'])
                    summary = f"{base_sum} ({hg}-{ag})"
                elif (home, away) in e0_scores:
                    hg, ag = e0_scores[(home, away)]
                    summary = f"{base_sum} ({hg}-{ag})"
                else:
                    summary = base_sum

                rows.append({
                    'MatchDay': matchday,
                    'Date': date_str,
                    'HomeTeam': home,
                    'AwayTeam': away,
                    'Summary': summary
                })

            fixtures_df = pd.DataFrame(rows).sort_values(['MatchDay', 'Date', 'HomeTeam']).reset_index(drop=True)
            fixtures_df.to_csv(fixtures_csv_path, index=False)
            print(f"Synced {len(fixtures_df)} fixtures (with explicit MatchDay) from FPL API to {fixtures_csv_path}")
            return fixtures_df
    except Exception as e:
        print(f"Warning: FPL API sync skipped ({e}); keeping local {fixtures_csv_path}.")

    # Offline fallback: ensure MatchDay column exists and apply any scores from cached E0_2627.csv
    if os.path.exists(fixtures_csv_path):
        fixtures_df = pd.read_csv(fixtures_csv_path)
        if 'MatchDay' not in fixtures_df.columns:
            fixtures_df.insert(0, 'MatchDay', (fixtures_df.index // 10) + 1)
        if e0_scores:
            for idx, r in fixtures_df.iterrows():
                key = (r['HomeTeam'], r['AwayTeam'])
                if key in e0_scores and not re.search(r'\(\d+-\d+\)', str(r.get('Summary', ''))):
                    hg, ag = e0_scores[key]
                    base = re.sub(r'\s*\(\d+-\d+\)', '', str(r['Summary'])).strip()
                    fixtures_df.at[idx, 'Summary'] = f"{base} ({hg}-{ag})"
        fixtures_df.to_csv(fixtures_csv_path, index=False)
        return fixtures_df
    return pd.DataFrame()


def parse_completed_fixtures_from_raw(raw_dir='data/raw', hist_dir='data/raw/historical'):
    """
    Parse completed match results from fixtures_raw.csv (where Summary contains score in 'Home - Away (H-A)' format),
    enriching each completed match with real stats (HST, AST, HR, AR, HxG, AxG) from E0_2627.csv when available.
    Returns (completed_df, unplayed_fixtures_df).
    """
    fixtures_csv_path = os.path.join(raw_dir, "fixtures_raw.csv")
    if not os.path.exists(fixtures_csv_path):
        return pd.DataFrame(), pd.DataFrame()
        
    fixtures_df = pd.read_csv(fixtures_csv_path)

    # Load real 2026/27 match stats from E0_2627.csv if available
    e0_stats = {}
    e0_path = os.path.join(hist_dir, "E0_2627.csv")
    if os.path.exists(e0_path):
        try:
            e0_df = pd.read_csv(e0_path, on_bad_lines='skip').dropna(subset=['HomeTeam', 'AwayTeam'])
            e0_df['HomeTeam'] = e0_df['HomeTeam'].apply(clean_team_name)
            e0_df['AwayTeam'] = e0_df['AwayTeam'].apply(clean_team_name)
            for _, erow in e0_df.iterrows():
                e0_stats[(erow['HomeTeam'], erow['AwayTeam'])] = erow
        except Exception as e:
            print(f"Warning: could not parse {e0_path} for match stats: {e}")
    
    completed_matches = []
    unplayed_fixtures = []
    
    for idx, row in fixtures_df.iterrows():
        summary = str(row.get('Summary', ''))
        # Check if score present: e.g. "Arsenal - Coventry City (3-0)"
        score_match = re.search(r'\((\d+)-(\d+)\)', summary)
        
        if score_match:
            hg = int(score_match.group(1))
            ag = int(score_match.group(2))
            ftr = 'H' if hg > ag else ('A' if ag > hg else 'D')
            home = clean_team_name(row['HomeTeam'])
            away = clean_team_name(row['AwayTeam'])
            stats_row = e0_stats.get((home, away))

            def _stat(col, default, cast=int):
                if stats_row is not None and col in stats_row and pd.notna(stats_row[col]):
                    return cast(stats_row[col])
                return default

            match_rec = {
                'Season': '2026-2027',
                'Date': str(row['Date']),
                'HomeTeam': home,
                'AwayTeam': away,
                'FTHG': hg,
                'FTAG': ag,
                'FTR': ftr,
                'HTHG': _stat('HTHG', 0),
                'HTAG': _stat('HTAG', 0),
                'HTR': str(stats_row['HTR']) if (stats_row is not None and 'HTR' in stats_row and pd.notna(stats_row['HTR'])) else 'D',
                'HS': _stat('HS', 12),
                'AS': _stat('AS', 10),
                'HST': _stat('HST', 4),
                'AST': _stat('AST', 3),
                'HF': _stat('HF', 11),
                'AF': _stat('AF', 11),
                'HC': _stat('HC', 5),
                'AC': _stat('AC', 4),
                'HY': _stat('HY', 2),
                'AY': _stat('AY', 2),
                'HR': _stat('HR', 0),
                'AR': _stat('AR', 0),
                'HxG': _stat('HxG', float('nan'), float),
                'AxG': _stat('AxG', float('nan'), float),
            }
            completed_matches.append(match_rec)
        else:
            unplayed_fixtures.append(row.to_dict())
            
    completed_df = pd.DataFrame(completed_matches)
    unplayed_df = pd.DataFrame(unplayed_fixtures)
    
    print(f"Parsed {len(completed_df)} completed matches and {len(unplayed_df)} unplayed fixtures from {fixtures_csv_path}.")
    return completed_df, unplayed_df

def run_collection_pipeline():
    print("=== STARTING DATA COLLECTION PIPELINE ===")
    download_historical_data()
    sync_live_fixtures_and_results()
    save_squad_values()
    save_transfers()
    save_managers()
    print("=== DATA COLLECTION PIPELINE COMPLETED ===")

if __name__ == "__main__":
    run_collection_pipeline()


