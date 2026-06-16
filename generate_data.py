import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)
np.random.seed(42)
n_samples = 12000

cities = {
    'Mumbai': 'Tier1', 'Delhi': 'Tier1', 'Chennai': 'Tier1', 'Ahmedabad': 'Tier1',
    'Gandhinagar': 'Tier2', 'Jaipur': 'Tier2', 'Agra': 'Tier2', 'Surat': 'Tier2', 
    'Indore': 'Tier2', 'Vadodara': 'Tier2', 'Bhopal': 'Tier2', 'Lucknow': 'Tier2',
    'Rajkot': 'Tier3', 'Anand': 'Tier3', 'Jodhpur': 'Tier3', 'Mysuru': 'Tier3', 
    'Bhavnagar': 'Tier3', 'Udaipur': 'Tier3',
    'Junagadh': 'Tier4', 'Sikar': 'Tier4'
}
city_names = list(cities.keys())
selected_cities = np.random.choice(city_names, n_samples)
tiers = [cities[c] for c in selected_cities]

house_types = ['Apartment', 'Villa', 'Bungalow', 'Penthouse', 'Townhouse', 'Farmhouse']

df = pd.DataFrame({
    'city': selected_cities,
    'tier': tiers,
    'house_type': np.random.choice(house_types, n_samples),
    'area_sqft': np.random.randint(350, 4000, n_samples),
    'bedrooms': np.random.randint(1, 8, n_samples),
    'bathrooms': np.random.randint(1, 8, n_samples),
    'property_age': np.random.randint(0, 40, n_samples),
    'parking_spaces': np.random.randint(0, 5, n_samples),
    'quality_of_life_score': np.round(np.random.uniform(40, 95, n_samples), 2),
    'safety_score': np.round(np.random.uniform(35, 95, n_samples), 2),
    'aqi_mean': np.round(np.random.uniform(20, 220, n_samples), 2),
    'transport_score': np.round(np.random.uniform(30, 99, n_samples), 2),
    'investment_score': np.round(np.random.uniform(30, 99, n_samples), 2)
})

# Pricing logic based on Tier
tier_base = {'Tier1': 15000000, 'Tier2': 8000000, 'Tier3': 4000000, 'Tier4': 2000000}
ht_mult = {'Penthouse': 2.5, 'Villa': 2.0, 'Farmhouse': 1.8, 'Bungalow': 1.5, 'Townhouse': 1.2, 'Apartment': 1.0}

prices = []
for idx, row in df.iterrows():
    base = tier_base[row['tier']]
    mult = ht_mult[row['house_type']]
    
    price = (
        (base * mult) +
        (row['area_sqft'] * 8000) +
        (row['bedrooms'] * 500000) +
        (row['bathrooms'] * 300000) -
        (row['property_age'] * 100000) +
        (row['parking_spaces'] * 400000) +
        (row['quality_of_life_score'] * 50000) +
        (row['safety_score'] * 40000) +
        (row['transport_score'] * 30000) +
        (row['investment_score'] * 60000) -
        (row['aqi_mean'] * 15000) +
        np.random.normal(0, 500000)
    )
    prices.append(max(int(price), 1500000))

df['price_inr'] = prices
df.to_csv("data/synthetic_house_prices_12000.csv", index=False)
print("Generated data/synthetic_house_prices_12000.csv")
