import streamlit as st

st.set_page_config(page_title="AgriChain AI", layout="wide")

# Define each independent app as a Page
app_1 = st.Page("apps/dashboard.py", title="EDA Dashboard", icon="📰", default=True)
app_2 = st.Page("apps/classifier.py", title="Complaint Classifier", icon="📊")
app_3 = st.Page("apps/rag.py", title="RAG Knowledge Assistant", icon="📊")
app_4 = st.Page("apps/resolution.py", title="Resolution", icon="📊")

# Group them in the navigation menu
pg = st.navigation([app_1,app_2,app_3,app_4])

pg.run()
