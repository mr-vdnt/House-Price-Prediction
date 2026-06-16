import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Property Intelligence Platform", page_icon="🏢", layout="wide")

def format_inr(number):
    s, *d = str(number).partition(".")
    r = ",".join([s[x-2:x] for x in range(-3, -len(s), -2)][::-1] + [s[-3:]])
    return f"₹{r}" + ("." + d[1][:2] if d else "")

@st.cache_resource
def load_model():
    return joblib.load('models/property_intelligence_model.joblib')

model = load_model()

cities_tier_map = {
    'Mumbai': 'Tier1', 'Delhi': 'Tier1', 'Chennai': 'Tier1', 'Ahmedabad': 'Tier1',
    'Gandhinagar': 'Tier2', 'Jaipur': 'Tier2', 'Agra': 'Tier2', 'Surat': 'Tier2', 
    'Indore': 'Tier2', 'Vadodara': 'Tier2', 'Bhopal': 'Tier2', 'Lucknow': 'Tier2',
    'Rajkot': 'Tier3', 'Anand': 'Tier3', 'Jodhpur': 'Tier3', 'Mysuru': 'Tier3', 
    'Bhavnagar': 'Tier3', 'Udaipur': 'Tier3',
    'Junagadh': 'Tier4', 'Sikar': 'Tier4'
}

st.title("🏢 Property Intelligence Platform")
st.write("A next-generation AI valuation system analyzing physical structure, amenities, and socio-environmental factors.")

tab1, tab2, tab3 = st.tabs(["🏠 Property Details", "📍 Location", "🌍 Intelligence & Environment"])

with tab1:
    st.subheader("Physical Characteristics")
    col1, col2 = st.columns(2)
    with col1:
        house_type = st.selectbox("House Type", ['Apartment', 'Villa', 'Bungalow', 'Penthouse', 'Townhouse', 'Farmhouse'])
        area = st.slider("Built-up Area (sqft)", 350, 5000, 1500, step=50)
        age = st.slider("Property Age (years)", 0, 50, 5)
    with col2:
        bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6, 7, 8], index=2)
        bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6, 7, 8], index=1)
        garage = st.selectbox("Covered Parking (spaces)", [0, 1, 2, 3, 4], index=1)

with tab2:
    st.subheader("City & Geography")
    colA, colB = st.columns(2)
    with colA:
        city = st.selectbox("Select City", list(cities_tier_map.keys()))
        tier = cities_tier_map[city]
    with colB:
        st.info(f"🏙️ **{city}** is classified as a **{tier}** city. The city tier massively dictates the baseline price of real estate.")
        
with tab3:
    st.subheader("Socio-Environmental Indicators")
    colX, colY = st.columns(2)
    with colX:
        aqi = st.slider("☁️ Air Quality Index (AQI)", 10, 300, 80)
        if aqi <= 50: st.caption("🟢 Good")
        elif aqi <= 100: st.caption("🟡 Moderate")
        elif aqi <= 200: st.caption("🟠 Unhealthy")
        else: st.caption("🔴 Hazardous")
        safety = st.slider("🛡️ Safety & Security Score (0-100)", 0, 100, 85)
    with colY:
        qol = st.slider("🌟 Quality of Life Score (0-100)", 0, 100, 80)
        inv = st.slider("📈 Investment Potential (0-100)", 0, 100, 75)
        trans = st.slider("🚇 Transport Connectivity Score (0-100)", 0, 100, 80)

# Input construction
input_data = pd.DataFrame({
    'city': [city],
    'tier': [tier],
    'house_type': [house_type],
    'area_sqft': [area],
    'bedrooms': [bedrooms],
    'bathrooms': [bathrooms],
    'property_age': [age],
    'parking_spaces': [garage],
    'quality_of_life_score': [qol],
    'safety_score': [safety],
    'aqi_mean': [aqi],
    'transport_score': [trans],
    'investment_score': [inv]
})

input_data['city'] = input_data['city'].astype('category')
input_data['tier'] = input_data['tier'].astype('category')
input_data['house_type'] = input_data['house_type'].astype('category')

price = int(model.predict(input_data)[0])

st.markdown("---")
st.header("📋 Comprehensive Property Report")

report1, report2, report3 = st.columns(3)
with report1:
    st.metric("Estimated Market Value", format_inr(price))
    st.metric("Expected 5-Year Appreciation", f"+{int((inv/100)*30)}%")
with report2:
    st.metric("Livability Score", f"{qol}/100")
    st.metric("Neighborhood Safety", f"{safety}/100")
with report3:
    st.metric("Environmental Risk (AQI)", f"{aqi}")
    st.metric("City Tier", tier)
