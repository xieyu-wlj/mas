import os
import csv
from typing import List, Dict, Optional

class MMLUDataset:
    """
    MMLU Dataset Loader
    Handles loading of MMLU dataset from local directory.
    """
    def __init__(self, data_dir: str):
        """
        Initialize MMLU Dataset Loader
        
        Args:
            data_dir: Path to the extracted data directory (containing dev, val, test folders)
        """
        self.data_dir = data_dir
        self.subjects = self._get_subjects()
        
    def _get_subjects(self) -> List[str]:
        """Discover all available subjects from the dev folder"""
        dev_dir = os.path.join(self.data_dir, "dev")
        if not os.path.exists(dev_dir):
            return []
            
        subjects = set()
        for filename in os.listdir(dev_dir):
            if filename.endswith("_dev.csv"):
                subject = filename.replace("_dev.csv", "")
                subjects.add(subject)
        return sorted(list(subjects))

    def load(self, split: str = "dev", subjects: Optional[List[str]] = None) -> List[Dict]:
        """
        Load data for specific split and subjects
        
        Args:
            split: One of 'dev', 'val', 'test'
            subjects: List of subjects to load. If None, load all.
            
        Returns:
            List of dictionaries containing question data
        """
        if split not in ["dev", "val", "test"]:
            raise ValueError("Split must be one of 'dev', 'val', 'test'")
            
        target_dir = os.path.join(self.data_dir, split)
        if not os.path.exists(target_dir):
            raise FileNotFoundError(f"Directory not found: {target_dir}")
            
        target_subjects = subjects if subjects else self.subjects
        all_data = []
        
        for subject in target_subjects:
            file_path = os.path.join(target_dir, f"{subject}_{split}.csv")
            if not os.path.exists(file_path):
                print(f"Warning: File not found for subject {subject} in {split} split")
                continue
                
            try:
                # MMLU CSVs have no header: Question, A, B, C, D, Answer
                with open(file_path, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) < 6:
                            continue
                        
                        item = {
                            "question": str(row[0]),
                            "options": {
                                "A": str(row[1]),
                                "B": str(row[2]),
                                "C": str(row[3]),
                                "D": str(row[4])
                            },
                            "answer": str(row[5]),
                            "subject": subject,
                            "split": split
                        }
                        all_data.append(item)
                    
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                
        return all_data

if __name__ == "__main__":
    # Simple verification
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming standard structure mas_ex/datasets/mmlu_loader.py -> mas_ex/datasets/data
    data_path = os.path.join(script_dir, "data")
    
    if os.path.exists(data_path):
        print(f"Loading MMLU from {data_path}...")
        loader = MMLUDataset(data_path)
        print(f"Found {len(loader.subjects)} subjects")
        
        data = loader.load(split="dev", subjects=["abstract_algebra"])
        print(f"Loaded {len(data)} items from abstract_algebra dev")
        if data:
            print("Sample item:")
            print(data[0])
    else:
        print(f"Data directory not found at {data_path}")
