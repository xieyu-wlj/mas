import sys
import os

print(f"CWD: {os.getcwd()}")
print(f"sys.path: {sys.path}")

target_dir = r"d:\Code\Python\paper-project\mas_ex"
if os.path.exists(target_dir):
    print(f"Target dir exists: {target_dir}")
    print(f"Contents: {os.listdir(target_dir)}")
    
    core_dir = os.path.join(target_dir, "core")
    if os.path.exists(core_dir):
        print(f"Core dir exists: {core_dir}")
        print(f"Contents of core: {os.listdir(core_dir)}")
    else:
        print("Core dir MISSING")
else:
    print("Target dir MISSING")

sys.path.insert(0, target_dir)

try:
    import core
    print(f"Core imported: {core}")
except ImportError as e:
    print(f"Import core failed: {e}")

try:
    from core.graph_environment import GraphEnvironment
    print("GraphEnvironment imported successfully")
except ImportError as e:
    print(f"Import GraphEnvironment failed: {e}")
except Exception as e:
    print(f"Other error importing GraphEnvironment: {e}")
