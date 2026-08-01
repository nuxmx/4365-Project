import streamlit as st
import fastf1
from fastf1.ergast import Ergast
import pandas as pd

st.set_page_config(page_title="Championship Tracker", layout="wide")

st.title("Who Can Still Win the Championship?")
st.markdown("Calculates the mathematical probability of winning based on maximum possible remaining points.")

@st.cache_data(ttl=3600)
def get_season_schedule(season):
    return fastf1.events.get_event_schedule(season, backend='ergast')

@st.cache_data(ttl=300)
def get_drivers_standings(season, round_number):
    ergast = Ergast()
    standings = ergast.get_driver_standings(season=season, round=round_number)
    return standings.content[0]

col1, col2 = st.columns(2)
with col1:
    SEASON = st.selectbox("Select Season", [2024, 2025, 2026], index=2)
with col2:
    ROUND = st.number_input("After which Round?", min_value=1, max_value=24, value=11, step=1)

try:
    events = get_season_schedule(SEASON)
    remaining_events = events[events['RoundNumber'] > ROUND]
    
    POINTS_FOR_SPRINT = 8 + 25
    POINTS_FOR_CONVENTIONAL = 25
    
    sprint_events = len(remaining_events.loc[remaining_events["EventFormat"] == "sprint_shootout"])
    conventional_events = len(remaining_events.loc[remaining_events["EventFormat"] == "conventional"])
    
    max_remaining_points = (sprint_events * POINTS_FOR_SPRINT) + (conventional_events * POINTS_FOR_CONVENTIONAL)

    driver_standings = get_drivers_standings(SEASON, ROUND)
    LEADER_POINTS = int(driver_standings.loc[0]['points'])

    st.subheader(f"Status after Round {ROUND}")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Races Remaining", value=len(remaining_events))
    m2.metric("Max Points Available", value=max_remaining_points)
    m3.metric("Leader's Points", value=LEADER_POINTS)

    st.divider()
    
    results = []
    for i, _ in enumerate(driver_standings.iterrows()):
        driver = driver_standings.loc[i]
        driver_max_points = int(driver["points"]) + max_remaining_points
        can_win = driver_max_points >= LEADER_POINTS
        
        team_name = "Unknown"
        if 'Constructor' in driver and driver['Constructor'] is not None:
            team_name = driver['Constructor']
        elif 'constructorName' in driver:
            team_name = driver['constructorName']
            
        results.append({
            "Pos": driver['position'],
            "Driver": f"{driver['givenName']} {driver['familyName']}",
            "Team": team_name,
            "Current Pts": int(driver["points"]),
            "Max Possible Pts": driver_max_points,
            "Can Win?": can_win
        })

    df_results = pd.DataFrame(results)

    st.dataframe(
        df_results.style.map(
            lambda x: 'background-color: #90EE90; color: black' if x == True else 'background-color: #FFB6C1; color: black', 
            subset=['Can Win?']
        ).format({"Current Pts": "{:.0f}", "Max Possible Pts": "{:.0f}"}),
        use_container_width=True,
        hide_index=True
    )

except Exception as e:
    st.error(f"Failed to load data. Error: {e}")
    st.info("Hint: Make sure you are using a valid Round number that has already happened in the selected season.")