import pandas as pd


def convert_sqft(x):

    try:
        if '-' in str(x):
            a, b = x.split('-')
            return (float(a) + float(b)) / 2
        return float(x)

    except:
        return None


def load_and_clean_data(path):

    df = pd.read_csv(path)

    # remove unused columns
    df = df.drop(['society', 'availability'], axis=1)

    # extract bhk
    df['bhk'] = df['size'].str.extract(r'(\d+)').astype(float)

    df = df.drop('size', axis=1)

    # convert sqft
    df['total_sqft'] = df['total_sqft'].apply(convert_sqft)

    df = df.dropna()

    # remove unrealistic values
    df = df[df['total_sqft'] > 300]
    df = df[df['price'] > 10]

    # calculate price per sqft (only for filtering)
    df['price_per_sqft'] = df['price'] * 100000 / df['total_sqft']

    df = df[df['price_per_sqft'] < 100000]
    df = df[df['price_per_sqft'] > 1000]

    df = df.drop('price_per_sqft', axis=1)

    # reduce location categories
    location_count = df['site_location'].value_counts()

    df['site_location'] = df['site_location'].apply(
        lambda x: x if location_count[x] >= 10 else 'other'
    )

    # encode categorical columns
    df = pd.get_dummies(df, columns=['site_location', 'area_type'])

    return df