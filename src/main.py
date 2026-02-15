import os
import subprocess
import sys

def run_pipeline():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Updated script sequence to include feature engineering
    scripts = [
        "data_preparation.py",
        "preprocessing.py",
        "feature_engineering.py",  # New step added here
        "model_comparison.py"
    ]
    
    print("🚀 Starting Sports vs. Politics Pipeline...")
    
    for script in scripts:
        script_path = os.path.join(src_dir, script)
        print(f"\n--- Running {script} ---")
        
        # Execute script and ensure it runs in the src directory
        result = subprocess.run([sys.executable, script_path], cwd=src_dir)
        
        if result.returncode != 0:
            print(f"❌ Error: {script} failed. Pipeline stopped.")
            sys.exit(1)
            
    print("\n✅ Full Pipeline Completed!")

if __name__ == "__main__":
    run_pipeline()