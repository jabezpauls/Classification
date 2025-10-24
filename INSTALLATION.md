# Installation Guide

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: At least 4GB (8GB recommended)
- **Storage**: ~500MB for dependencies + ~100MB for models
- **Optional**: CUDA-compatible GPU for faster training

## Installation Steps

### Step 1: Verify Python Installation

```bash
python3 --version
```

Expected output: `Python 3.8.x` or higher

If Python is not installed:
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3 python3-pip

# macOS
brew install python3

# Windows
# Download from https://www.python.org/downloads/
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Navigate to project directory
cd /home/lin/Workspace/aadhitya/gait_classifier

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# Linux/macOS:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all requirements
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python3 test_imports.py
```

Expected output:
```
============================================================
GAIT CLASSIFIER - ENVIRONMENT TEST
============================================================
...
Tests passed: 9/9
Tests failed: 0/9

✓ All imports successful! Environment is ready.
...
✓ Environment is fully set up and ready to use!
```

## Package Details

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| tensorflow | ≥2.10.0 | Deep learning framework |
| numpy | ≥1.21.0 | Numerical computing |
| pandas | ≥1.3.0 | Data manipulation |
| scikit-learn | ≥1.0.0 | Machine learning utilities |
| matplotlib | ≥3.4.0 | Plotting and visualization |
| seaborn | ≥0.11.0 | Statistical visualization |
| scipy | ≥1.7.0 | Scientific computing |

### Optional Dependencies (for GPU support)

```bash
# For NVIDIA GPU acceleration
pip install tensorflow-gpu

# Verify GPU availability
python3 -c "import tensorflow as tf; print('GPU:', tf.config.list_physical_devices('GPU'))"
```

## Manual Installation

If `requirements.txt` doesn't work, install packages individually:

```bash
pip install tensorflow>=2.10.0
pip install numpy>=1.21.0
pip install pandas>=1.3.0
pip install scikit-learn>=1.0.0
pip install matplotlib>=3.4.0
pip install seaborn>=0.11.0
pip install scipy>=1.7.0
```

## Common Issues and Solutions

### Issue 1: TensorFlow Installation Fails

**Problem**: Error during TensorFlow installation

**Solutions**:

1. **Use CPU version explicitly**:
   ```bash
   pip install tensorflow-cpu
   ```

2. **Install older version if latest fails**:
   ```bash
   pip install tensorflow==2.10.0
   ```

3. **For macOS with Apple Silicon**:
   ```bash
   pip install tensorflow-macos
   pip install tensorflow-metal  # For GPU acceleration
   ```

### Issue 2: "No module named 'sklearn'"

**Problem**: scikit-learn not found

**Solution**:
```bash
pip install scikit-learn
```

Note: The package is `scikit-learn` but imported as `sklearn`

### Issue 3: Matplotlib Backend Issues

**Problem**: "cannot connect to X server" or similar display errors

**Solution**:
Add to your script or set environment variable:
```python
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
```

Or:
```bash
export MPLBACKEND=Agg
```

### Issue 4: Memory Errors

**Problem**: Out of memory during training

**Solutions**:

1. **Reduce batch size**:
   ```bash
   python3 main.py --data_dir /path/to/data --batch_size 8
   ```

2. **Use gradient accumulation** (modify in `train.py`)

3. **Close other applications**

### Issue 5: Permission Errors

**Problem**: Permission denied when installing packages

**Solutions**:

1. **Use user installation**:
   ```bash
   pip install --user -r requirements.txt
   ```

2. **Use virtual environment** (recommended)

3. **Use sudo** (not recommended):
   ```bash
   sudo pip install -r requirements.txt
   ```

## Verification Checklist

After installation, verify:

- [ ] All packages imported successfully
- [ ] Data can be loaded
- [ ] Model can be created
- [ ] No error messages in test script

Run:
```bash
python3 test_imports.py
```

## Alternative Installation Methods

### Using Conda

```bash
# Create conda environment
conda create -n gait_classifier python=3.9

# Activate environment
conda activate gait_classifier

# Install packages
conda install tensorflow numpy pandas scikit-learn matplotlib seaborn scipy
```

### Using Docker

```dockerfile
FROM tensorflow/tensorflow:latest-gpu

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python3", "main.py", "--help"]
```

Build and run:
```bash
docker build -t gait_classifier .
docker run -v /path/to/data:/data gait_classifier python3 main.py --data_dir /data
```

## Post-Installation

### Download Dataset

If you don't have the dataset:

1. Visit PhysioNet: https://physionet.org/content/gaitpdb/1.0.0/
2. Download the database
3. Extract to a known location
4. Update `--data_dir` parameter when running scripts

### Quick Test

```bash
# Test data loading
python3 data_loader.py

# Test quick training (20 epochs)
python3 main.py --data_dir /path/to/data --mode train --epochs 20
```

## Getting Help

If installation issues persist:

1. **Check Python version**: Must be 3.8+
2. **Update pip**: `pip install --upgrade pip`
3. **Check error logs**: Note the specific error message
4. **Check system resources**: Ensure enough RAM and storage
5. **Try virtual environment**: Isolate from system packages

## Recommended Setup

For best experience:

```bash
# 1. Create project directory
mkdir -p ~/projects/gait_classifier
cd ~/projects/gait_classifier

# 2. Clone or copy project files
# (copy all .py files to this directory)

# 3. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 5. Verify installation
python3 test_imports.py

# 6. Test with dataset
python3 data_loader.py

# 7. Ready to use!
python3 main.py --help
```

## Next Steps

After successful installation:

1. Read `QUICKSTART.md` for usage instructions
2. Check `README.md` for detailed documentation
3. Run a test training: `python3 main.py --mode train --epochs 20`
4. Explore the code in individual modules
