import yaml
import sys

def compare_dicts(d1, d2, path='', discrepancies=None):
    if discrepancies is None:
        discrepancies = {
            'only_in_first': [],
            'only_in_second': [],
            'differences': []
        }
    
    # Combine and sort keys for consistent output
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    
    for key in keys:
        path_key = f"{path}.{key}" if path else key
        if key not in d1:
            discrepancies['only_in_second'].append((path_key, d2[key]))
        elif key not in d2:
            discrepancies['only_in_first'].append((path_key, d1[key]))
        else:
            val1 = d1[key]
            val2 = d2[key]
            if isinstance(val1, dict) and isinstance(val2, dict):
                compare_dicts(val1, val2, path_key, discrepancies)
            else:
                if val1 != val2:
                    discrepancies['differences'].append((path_key, val1, val2))
    return discrepancies

def print_discrepancies(discrepancies):
    if discrepancies['only_in_first']:
        print("\nOnly in first config:")
        print("-" * 20)
        for key, value in discrepancies['only_in_first']:
            print(f"  {key}: {value}")
    
    if discrepancies['only_in_second']:
        print("\nOnly in second config:")
        print("-" * 21)
        for key, value in discrepancies['only_in_second']:
            print(f"  {key}: {value}")
    
    if discrepancies['differences']:
        print("\nDifferences between configs:")
        print("-" * 27)
        for key, val1, val2 in discrepancies['differences']:
            print(f"  {key}:")
            print(f"    First config : {val1}")
            print(f"    Second config: {val2}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compare_cfgs.py <cfg1.yaml> <cfg2.yaml>")
        sys.exit(1)

    cfg1_file = sys.argv[1]
    cfg2_file = sys.argv[2]

    try:
        with open(cfg1_file, 'r') as f:
            cfg1 = yaml.safe_load(f) or {}
    except FileNotFoundError:
        print(f"Error: File '{cfg1_file}' not found.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing '{cfg1_file}': {e}")
        sys.exit(1)

    try:
        with open(cfg2_file, 'r') as f:
            cfg2 = yaml.safe_load(f) or {}
    except FileNotFoundError:
        print(f"Error: File '{cfg2_file}' not found.")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error parsing '{cfg2_file}': {e}")
        sys.exit(1)

    discrepancies = compare_dicts(cfg1, cfg2)
    print_discrepancies(discrepancies)
