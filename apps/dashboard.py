import streamlit as st
import pandas as pd

df = pd.read_csv("complaints_test.csv")

def run_streamlit_App():
    st.title("EDA Dashboard")
    # Convert the Series to a DataFrame with clear column names
    # Force conversion to datetime (handles mixed formats and timezones safely)
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', utc=True)
    
    # Optional: Remove timezone info so charts display clean local dates
    df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    
    # Bar chart: Complaints by Category
    st.subheader("Complaints by Category")
    category_counts = df.groupby(['category']).size().reset_index(name='Count')
    
    st.bar_chart(
        data=category_counts,
        x='category',
        y='Count',
        x_label='Complaint Category',
        y_label='Number of Complaints'
    )

    # Group 1: Count of Region entries over time
    region_counts = (
        df.groupby([pd.Grouper(key='timestamp', freq='D'), 'region'])
        .size()
        .reset_index(name='Count')
    )
    
    # Group 2: Count of Channel entries over time
    channel_counts = (
        df.groupby([pd.Grouper(key='timestamp', freq='D'), 'channel'])
        .size()
        .reset_index(name='Count')
    )
    
    # Display time charts side-by-side
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Complaints by Region Over Time")
        st.line_chart(
            data=region_counts,
            x='timestamp',
            y='Count',
            color='region',
            x_label='Date',
            y_label='Number of Complaints'
        )
        
    with col2:
        st.subheader("Complaints by Channel Over Time")
        st.line_chart(
            data=channel_counts,
            x='timestamp',
            y='Count',
            color='channel',
            x_label='Date',
            y_label='Number of Complaints'
        )

if __name__ == "__main__":
    run_streamlit_App()