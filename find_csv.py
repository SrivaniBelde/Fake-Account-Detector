import os


def find_csv_files():
    print("🔍 Searching for CSV files...")
    print(f"Current directory: {os.getcwd()}")
    print("\n" + "="*50)

    # Search in current directory and subdirectories
    csv_files = []

    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith('.csv'):
                full_path = os.path.join(root, file)
                csv_files.append((file, full_path))
                print(f"📁 Found: {file}")
                print(f"   Path: {full_path}")
                print(
                    f"   Size: {os.path.getsize(full_path) if os.path.exists(full_path) else 'N/A'} bytes")

    if not csv_files:
        print("❌ No CSV files found in current directory or subdirectories")
        print("\n💡 Please make sure your CSV file is in one of these locations:")
        print("   - In the same folder as your Python script")
        print("   - In a 'data' folder within the current directory")
    else:
        print(f"\n✅ Found {len(csv_files)} CSV file(s)")

    return csv_files


# Also check what's in the data directory specifically
print("Checking 'data' directory contents:")
if os.path.exists('data'):
    data_files = os.listdir('data')
    if data_files:
        print("Files in 'data' directory:")
        for file in data_files:
            print(f"   - {file}")
    else:
        print("   'data' directory is empty")
else:
    print("   'data' directory does not exist")

print("\n" + "="*50)
csv_files = find_csv_files()

# If we found CSV files, suggest the fix
if csv_files:
    print("\n🎯 SOLUTION: Update your model_training.py with the correct path:")
    for csv_file, full_path in csv_files:
        print(f"   Change the path to: '{full_path.replace('./', '')}'")
