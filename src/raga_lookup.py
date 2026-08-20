import json
import os

def get_rasa_for_raga(raga_name):
    # Reads from your specific uploaded JSON file name
    json_path = 'raga-to-rasa.json'
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as jf:
                data = json.load(jf)
                print(f"DEBUG: In raga_lookup.py, loaded JSON data type: {type(data)}")
                # Print the first item or a snippet of data to check its structure
                if isinstance(data, list) and len(data) > 0:
                    print(f"DEBUG: In raga_lookup.py, first item type: {type(data[0])}")
                    print(f"DEBUG: In raga_lookup.py, first item content: {data[0]}")
                else:
                    print(f"DEBUG: In raga_lookup.py, loaded JSON data: {data}")

                # Matches raga name inside your json mapping
                for item in data:
                    if isinstance(item, dict): # Ensure item is a dictionary before calling .get
                        if item.get('raga', '').lower().strip() == raga_name.lower().strip():
                            return item.get('rasa_primary', 'unknown')
                    else:
                        print(f"DEBUG: In raga_lookup.py, item in iteration is not a dict: {type(item)}, value: {item}")
        except Exception as e:
            print(f"Error reading JSON in raga_lookup.py: {e}")

    # Quick fallback if JSON lookup misses or file isn't found
    fallback = {
        "bhairav": "shanti",
        "yaman": "shringara",
        "malkauns": "karuna",
        "mohana": "veera"
    }
    return fallback.get(raga_name.lower().strip(), "unknown")