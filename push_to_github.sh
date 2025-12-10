#!/bin/bash

# Script to push YOLO ONNX Assessment to GitHub
# Usage: ./push_to_github.sh YOUR_GITHUB_USERNAME

if [ -z "$1" ]; then
    echo "Usage: ./push_to_github.sh YOUR_GITHUB_USERNAME"
    echo ""
    echo "First, create a repository on GitHub:"
    echo "1. Go to https://github.com/new"
    echo "2. Repository name: yolo-onnx-assessment"
    echo "3. DO NOT initialize with README (we already have one)"
    echo "4. Click 'Create repository'"
    echo ""
    echo "Then run this script with your GitHub username"
    exit 1
fi

GITHUB_USERNAME=$1
REPO_NAME="yolo-onnx-assessment"

echo "Setting up GitHub remote..."
git remote add origin https://github.com/${GITHUB_USERNAME}/${REPO_NAME}.git 2>/dev/null || \
  git remote set-url origin https://github.com/${GITHUB_USERNAME}/${REPO_NAME}.git

echo "Setting branch to main..."
git branch -M main

echo "Pushing to GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Successfully pushed to GitHub!"
    echo "View your repository at: https://github.com/${GITHUB_USERNAME}/${REPO_NAME}"
else
    echo ""
    echo "✗ Push failed. Make sure:"
    echo "  1. You've created the repository on GitHub"
    echo "  2. You have the correct permissions"
    echo "  3. You're authenticated (check: gh auth status)"
fi

