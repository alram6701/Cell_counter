import os
import numpy as np
import pandas as pd
from PIL import Image
import skimage as ski

from tqdm import tqdm

image_folder = '/home/abby/Downloads/Precit2.jpg'

output_csv = 'output_data.csv'
data_rows = []

def extract_features(image):
    image = image.convert('L')
    image = np.array(image)

    image = (image - np.min(image)) / (np.max(image) - np.min(image))

    mean_intensity = np.mean(image) * 10
    std_intensity = np.std(image) * 10
    contrast = np.max(image) - np.min(image)
    edges = feature.canny(image).sum() / image.size * 10
    uniformity = ((np.histogram(image.flatten(), bins=10)[0])**2).sum()
    entropy = -np.sum((image/np.sum(image)) * np.log2(image/np.sum(image) + 1e-8))
    bright_spots = np.sum(image > 0.8) / image.size * 10
    dark_spots = np.sum(image < 0.2) / image.size * 10
    edge_density = edges
    
    features = [
        np.clip(mean_intensity, 1, 10),
        np.clip(std_intensity, 1, 10),
        np.clip(contrast, 1, 10),
        np.clip(edges, 1, 10),
        np.clip(uniformity/1e5, 1, 10),
        np.clip(entropy, 1, 10),
        np.clip(bright_spots, 1, 10),
        np.clip(dark_spots, 1, 10),
        np.clip(edge_density, 1, 10),
    ]
    return features

# Loop through images
id_counter = 1000000

for filename in tqdm(os.listdir(image_folder)):
    if filename.endswith('.png'):
        image_path = os.path.join(image_folder, filename)
        image = Image.open(image_path)
        
        features = extract_features(image)
        sample_code_number = id_counter
        label = 2  
        
        row = [sample_code_number] + features + [label]
        data_rows.append(row)
        
        id_counter += 1

columns = [
    'Sample Code Number',
    'Clump Thickness',
    'Uniformity of Cell Size',
    'Uniformity of Cell Shape',
    'Marginal Adhesion',
    'Single Epithelial Cell Size',
    'Bare Nuclei',
    'Bland Chromatin',
    'Normal Nucleoli',
    'Mitoses',
    'Class'
]

df = pd.DataFrame(data_rows, columns=columns)
df.to_csv(output_csv, index=False)

print(f"Saved dataset with {len(df)} samples to {output_csv}")
