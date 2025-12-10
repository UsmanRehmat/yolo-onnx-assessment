# Push to GitHub Instructions

## Step 1: Create a GitHub Repository

1. Go to https://github.com/new
2. Repository name: `yolo-onnx-assessment` (or your preferred name)
3. Description: "YOLO11 PyTorch to ONNX conversion and inference comparison"
4. Choose Public or Private
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

## Step 2: Add Remote and Push

After creating the repository, GitHub will show you commands. Use these:

```bash
# Add the remote (replace YOUR_USERNAME with your GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/yolo-onnx-assessment.git

# Or if you prefer SSH:
# git remote add origin git@github.com:YOUR_USERNAME/yolo-onnx-assessment.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Alternative: Quick Push Script

You can also run this script (after updating YOUR_USERNAME):

```bash
#!/bin/bash
GITHUB_USERNAME="YOUR_USERNAME"
REPO_NAME="yolo-onnx-assessment"

git remote add origin https://github.com/${GITHUB_USERNAME}/${REPO_NAME}.git 2>/dev/null || \
  git remote set-url origin https://github.com/${GITHUB_USERNAME}/${REPO_NAME}.git

git branch -M main
git push -u origin main
```

## Verify

After pushing, visit: `https://github.com/YOUR_USERNAME/yolo-onnx-assessment`

