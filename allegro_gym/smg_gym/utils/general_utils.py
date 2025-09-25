import os

def is_directory_empty(directory):
    """
    Check if a directory is empty or not.
    
    Args:
    - directory (str): Path to the directory to check.
    
    Returns:
    - bool: True if the directory is empty, False otherwise.
    """
    return not any(True for _ in os.scandir(directory))