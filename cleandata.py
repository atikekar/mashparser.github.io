import json 
import requests
from PIL import Image
from main import rule_of_thirds, get_dominant_colors, color_harmony, get_words, get_depth




def process_images(json_file): 
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    for i, post in enumerate(data[:100]):
        url = post.get('displayUrl')
        if not url: continue
        
        try: 
            img = Image.open(requests.get(url, stream=True).raw)
            id = post.get('id')
            img.save(f"data/{id}.jpg")
            print(f"Saved image {i+1}/100")

        except Exception as e:
            print(f"Error saving image {i}: {e}")
            continue
    

def process_data(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    results = []
    
    for i, post in enumerate(data[:100]):
        url = post.get('displayUrl')
        if not url: continue
        
        try:
            # Download image
            id = post.get('id')
            cur_img = f"data/{id}.jpg"
            
            
            # Extract features safely
            dom_colors = get_dominant_colors(cur_img)
            
            entry = {
                'id': id,
                'likes': post.get('likesCount', 0),
                'rule_of_thirds_dist': rule_of_thirds(cur_img),
                'depth': get_depth(cur_img),
                'word_count': get_words(cur_img),
                'harmony': color_harmony(cur_img),
                # Flatten color 1 (most dominant)
                'c1_r': dom_colors[0][0],
                'c1_g': dom_colors[0][1],
                'c1_b': dom_colors[0][2]
            }
            results.append(entry)
            print(f"Processed image {i+1}/100")
            
        except Exception as e:
            print(f"Error on image {i}: {e}")

    return results 
        
            
process_images('igdataset.json')
df = process_data('igdataset.json') 
df.to_csv('processed_data.csv', index=False)
print("Dataset saved as processed_data.csv")

