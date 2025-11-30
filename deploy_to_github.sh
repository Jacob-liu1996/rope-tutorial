#!/bin/bash

# RoPE 项目 GitHub 部署脚本
# 使用方法：
# 1. 在 GitHub 上创建一个新仓库（不要初始化 README、.gitignore 或 license）
# 2. 运行此脚本：./deploy_to_github.sh <你的GitHub用户名> <仓库名>
#    例如：./deploy_to_github.sh jacob_liu1996 rope-tutorial

set -e

if [ $# -lt 2 ]; then
    echo "❌ 错误：缺少参数"
    echo "使用方法: $0 <GitHub用户名> <仓库名>"
    echo "示例: $0 jacob_liu1996 rope-tutorial"
    exit 1
fi

GITHUB_USER=$1
REPO_NAME=$2
REPO_URL="https://github.com/${GITHUB_USER}/${REPO_NAME}.git"

echo "🚀 开始部署到 GitHub..."
echo "   仓库: ${REPO_URL}"
echo ""

# 检查是否已经有远程仓库
if git remote get-url origin >/dev/null 2>&1; then
    echo "⚠️  检测到已存在的远程仓库，将更新为新的 URL"
    git remote set-url origin ${REPO_URL}
else
    echo "✅ 添加远程仓库..."
    git remote add origin ${REPO_URL}
fi

# 检查当前分支
CURRENT_BRANCH=$(git branch --show-current)
echo "📌 当前分支: ${CURRENT_BRANCH}"

# 推送代码
echo ""
echo "📤 推送代码到 GitHub..."
git push -u origin ${CURRENT_BRANCH}

echo ""
echo "✅ 完成！"
echo "🌐 你的仓库地址: ${REPO_URL}"
echo ""
echo "💡 提示：如果推送失败，请确保："
echo "   1. 你已经在 GitHub 上创建了仓库: ${REPO_NAME}"
echo "   2. 你有该仓库的写入权限"
echo "   3. 如果使用 HTTPS，需要配置 GitHub 认证（Personal Access Token）"
echo "   4. 如果使用 SSH，需要配置 SSH 密钥"

