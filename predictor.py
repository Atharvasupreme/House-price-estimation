import os
import pickle
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "pune_house_model.pkl")
COLUMN_PATH = os.path.join(BASE_DIR, "models", "model_columns.pkl")


class HousePricePredictor:

    def __init__(self):

        self.model = pickle.load(open(MODEL_PATH, "rb"))
        self.columns = pickle.load(open(COLUMN_PATH, "rb"))

    def predict(self, sqft, bath, balcony, bhk, location):

        data = np.zeros(len(self.columns))

        if "total_sqft" in self.columns:
            data[self.columns.get_loc("total_sqft")] = sqft

        if "bath" in self.columns:
            data[self.columns.get_loc("bath")] = bath

        if "balcony" in self.columns:
            data[self.columns.get_loc("balcony")] = balcony

        if "bhk" in self.columns:
            data[self.columns.get_loc("bhk")] = bhk

        loc_column = "site_location_" + location

        if loc_column in self.columns:
            data[self.columns.get_loc(loc_column)] = 1

        price = self.model.predict([data])[0]

        price = max(price, 0)

        return round(price, 2)