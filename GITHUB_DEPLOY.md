# 📤 上传到 GitHub 指南

本指南将帮助你把这个 RoPE 教程项目上传到 GitHub。

## 方法一：使用部署脚本（推荐）

### 步骤 1: 在 GitHub 上创建仓库

1. 登录 [GitHub](https://github.com)
2. 点击右上角的 **+** 号，选择 **New repository**
3. 填写仓库信息：
   - **Repository name**: `rope-tutorial` (或你喜欢的名字)
   - **Description**: `RoPE (旋转位置编码) 学习教程 - 通过代码理解 RoPE 的原理和实现`
   - **Visibility**: 选择 Public 或 Private
   - ⚠️ **重要**: 不要勾选 "Add a README file"、"Add .gitignore" 或 "Choose a license"（因为本地已经有了）
4. 点击 **Create repository**

### 步骤 2: 运行部署脚本

```bash
# 替换为你的 GitHub 用户名和仓库名
./deploy_to_github.sh <你的GitHub用户名> <仓库名>

# 例如：
./deploy_to_github.sh jacob_liu1996 rope-tutorial
```

### 步骤 3: 如果使用 HTTPS，可能需要认证

如果推送时提示需要认证，你有两个选择：

**选项 A: 使用 Personal Access Token (推荐)**
1. 访问 https://github.com/settings/tokens
2. 点击 "Generate new token (classic)"
3. 选择权限：至少勾选 `repo`
4. 生成 token 并复制
5. 推送时，用户名输入你的 GitHub 用户名，密码输入 token

**选项 B: 使用 SSH (更安全)**
1. 生成 SSH 密钥（如果还没有）：
   ```bash
   ssh-keygen -t ed25519 -C "your_email@example.com"
   ```
2. 将公钥添加到 GitHub：https://github.com/settings/keys
3. 修改远程 URL 为 SSH：
   ```bash
   git remote set-url origin git@github.com:<用户名>/<仓库名>.git
   ```

---

## 方法二：手动执行命令

如果你不想使用脚本，可以手动执行以下命令：

### 1. 在 GitHub 上创建仓库（同上）

### 2. 添加远程仓库

```bash
# 替换为你的实际信息
git remote add origin https://github.com/<你的用户名>/<仓库名>.git

# 或者使用 SSH
git remote add origin git@github.com:<你的用户名>/<仓库名>.git
```

### 3. 推送代码

```bash
git push -u origin main
```

---

## 验证

推送成功后，访问你的 GitHub 仓库页面，你应该能看到所有文件都已经上传了。

## 后续更新

以后如果有新的更改，只需要：

```bash
git add .
git commit -m "你的提交信息"
git push
```

---

## 常见问题

### Q: 提示 "remote origin already exists"
A: 说明已经配置了远程仓库，可以：
```bash
# 查看当前远程仓库
git remote -v

# 如果需要更新 URL
git remote set-url origin <新的URL>
```

### Q: 推送时提示认证失败
A: 参考上面的"步骤 3"配置认证方式。

### Q: 想使用不同的分支名
A: 如果 GitHub 仓库默认分支是 `master` 而不是 `main`：
```bash
git push -u origin main:master
```

---

祝你上传顺利！🎉

