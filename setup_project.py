import os

def create_structure():
    # Define the directory structure
    folders = [
        'data/train',
        'data/test',
        'models',
        'outputs',
        'src',
        'notebooks',
        'docs'
    ]

    # Define files to create with basic content
    files = {
        'src/__init__.py': '',
        'requirements.txt': 'tensorflow==2.15.0\nnumpy\nmatplotlib\nscikit-learn\nopencv-python',
        '.gitignore': 'data/\nmodels/*.h5\noutputs/*.png\n__pycache__/\n.vscode/\nvenv/',
        'README.md': '# AI-Powered Medical Image Analysis System\n\nFull documentation coming soon.'
    }

    print("🚀 Starting project setup...")

    # Create Folders
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"✔ Created Folder: {folder}")

    # Create Files
    for file_path, content in files.items():
        if not os.path.exists(file_path):
            with open(file_path, 'w') as f:
                f.write(content)
            print(f"✔ Created File: {file_path}")

    print("\n✅ Project structure is ready!")
    print("Next step: Place your 'Normal' and 'Pneumonia' data inside 'data/train/'")

if __name__ == "__main__":
    create_structure()